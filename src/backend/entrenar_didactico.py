"""
Entrenamiento DIDÁCTICO: enseñar al modelo con ejemplos nuevos hechos a mano.

Este módulo es el "cerebro" del apartado "Enseñar al modelo" de la app. Sirve
para mostrar, paso a paso, cómo funciona el APRENDIZAJE SUPERVISADO:

1. El usuario sube una foto y marca dónde está el defecto (una caja) y de qué
   tipo es (la clase). Eso es la "respuesta correcta" (la etiqueta).
2. Guardamos esos ejemplos en FORMATO YOLO (una imagen + un .txt con las
   coordenadas normalizadas de cada caja y su clase).
3. Hacemos un reentrenamiento corto (fine-tuning) partiendo del modelo actual
   (best.pt). El modelo compara sus predicciones con nuestras etiquetas y ajusta
   sus pesos para equivocarse menos -> "aprende".

Las etiquetas YOLO usan coordenadas NORMALIZADAS (0 a 1) con el formato:
    <clase_id> <centro_x> <centro_y> <ancho> <alto>

Todo queda en data/mis_anotaciones/ para que sea fácil de inspeccionar.
"""

import json
import shutil
import time
from pathlib import Path

import yaml

from config import RAIZ, RUTA_MODELO

# Carpeta donde se guardan las anotaciones hechas a mano (dataset didáctico).
RUTA_ANOTACIONES = RAIZ / "data" / "mis_anotaciones"
CARPETA_IMAGENES = RUTA_ANOTACIONES / "images"
CARPETA_ETIQUETAS = RUTA_ANOTACIONES / "labels"

# Dónde se guardan los resultados del reentrenamiento y el modelo "aprendido".
CARPETA_RUNS = RAIZ / "runs" / "reentrenamiento"
RUTA_MODELO_REENTRENADO = RAIZ / "models" / "best_reentrenado.pt"

# Carpeta con el historial de modelos entrenados, para poder probarlos después.
CARPETA_MODELOS = RAIZ / "models" / "entrenados"

# Archivo con la lista de etiquetas (clases) que el usuario puede crear/reutilizar.
RUTA_ETIQUETAS = RUTA_ANOTACIONES / "etiquetas.json"

# Extensiones de imagen válidas.
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _asegurar_carpetas():
    """Crea las carpetas images/ y labels/ si no existen."""
    CARPETA_IMAGENES.mkdir(parents=True, exist_ok=True)
    CARPETA_ETIQUETAS.mkdir(parents=True, exist_ok=True)


def nombres_del_modelo(ruta_pesos=None):
    """
    Devuelve la lista de clases del modelo, EN EL MISMO ORDEN que aprendió.

    Es importante respetar ese orden: al reentrenar partiendo de best.pt, el
    data.yaml debe tener las clases en el mismo índice; si no, YOLO reiniciaría
    la "cabeza" de detección y perdería lo aprendido.
    """
    from ultralytics import YOLO

    pesos = str(ruta_pesos) if ruta_pesos else str(RUTA_MODELO)
    modelo = YOLO(pesos)
    nombres = modelo.names  # dict {0: "agujero", 1: "mancha", ...}
    return [nombres[i] for i in sorted(nombres)]


def guardar_anotacion(imagen, cajas):
    """
    Guarda una imagen anotada en formato YOLO.

    - imagen: objeto PIL.Image (la foto que subió el usuario).
    - cajas: lista de dicts, cada uno con las coordenadas YA NORMALIZADAS (0-1):
        {"clase_id": int, "cx": float, "cy": float, "w": float, "h": float}

    Devuelve (ruta_imagen, texto_etiqueta). El nombre del archivo es único para
    no sobrescribir ejemplos anteriores. El texto es el contenido del .txt, para
    poder mostrarlo en la app y ver cómo queda el dato supervisado.
    """
    _asegurar_carpetas()

    if not cajas:
        raise ValueError("No hay ninguna caja que guardar. Marca al menos un defecto.")

    # Nombre único basado en una marca de tiempo en milisegundos.
    nombre_base = f"ejemplo_{int(time.time() * 1000)}"

    # Guarda la imagen como JPG (RGB).
    ruta_img = CARPETA_IMAGENES / f"{nombre_base}.jpg"
    imagen.convert("RGB").save(ruta_img, "JPEG", quality=95)

    # Construye la etiqueta en formato YOLO: una línea por caja.
    lineas = []
    for c in cajas:
        # Nos aseguramos de que todo quede dentro del rango [0, 1].
        cx = min(max(c["cx"], 0.0), 1.0)
        cy = min(max(c["cy"], 0.0), 1.0)
        w = min(max(c["w"], 0.0), 1.0)
        h = min(max(c["h"], 0.0), 1.0)
        lineas.append(f"{int(c['clase_id'])} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    texto_etiqueta = "\n".join(lineas) + "\n"
    ruta_txt = CARPETA_ETIQUETAS / f"{nombre_base}.txt"
    ruta_txt.write_text(texto_etiqueta, encoding="utf-8")

    return ruta_img, texto_etiqueta


def contar_ejemplos():
    """Cuenta cuántas imágenes anotadas hay guardadas."""
    if not CARPETA_IMAGENES.exists():
        return 0
    return sum(1 for p in CARPETA_IMAGENES.iterdir() if p.suffix.lower() in EXTENSIONES)


def listar_imagenes():
    """Devuelve la lista de rutas de las imágenes anotadas (para la demo)."""
    if not CARPETA_IMAGENES.exists():
        return []
    return sorted(
        p for p in CARPETA_IMAGENES.iterdir() if p.suffix.lower() in EXTENSIONES
    )


def _leer_cajas(ruta_txt):
    """Lee un .txt de etiquetas YOLO y devuelve la lista de cajas normalizadas."""
    cajas = []
    if ruta_txt.exists():
        for linea in ruta_txt.read_text(encoding="utf-8").splitlines():
            partes = linea.split()
            if len(partes) == 5:
                cid, cx, cy, w, h = partes
                cajas.append({
                    "clase_id": int(cid),
                    "cx": float(cx), "cy": float(cy),
                    "w": float(w), "h": float(h),
                })
    return cajas


def resumen_ejemplos():
    """
    Devuelve los ejemplos guardados con sus cajas, para mostrar los previews.

    Cada elemento es {"imagen": Path, "cajas": [ {clase_id, cx, cy, w, h}, ... ]}.
    """
    ejemplos = []
    for img in listar_imagenes():
        txt = CARPETA_ETIQUETAS / (img.stem + ".txt")
        ejemplos.append({"imagen": img, "cajas": _leer_cajas(txt)})
    return ejemplos


def quitar_ejemplo(ruta_imagen):
    """Borra un ejemplo concreto (su imagen y su etiqueta)."""
    ruta_imagen = Path(ruta_imagen)
    txt = CARPETA_ETIQUETAS / (ruta_imagen.stem + ".txt")
    if ruta_imagen.exists():
        ruta_imagen.unlink()
    if txt.exists():
        txt.unlink()


def cambiar_etiqueta(ruta_imagen, nuevo_clase_id):
    """
    Cambia la categoría de un ejemplo: reescribe su .txt poniendo la clase nueva
    en todas sus cajas (conservando las coordenadas). Sirve para mover una imagen
    de una categoría a otra (p. ej. de 'agujero' a 'mancha').
    """
    ruta_imagen = Path(ruta_imagen)
    txt = CARPETA_ETIQUETAS / (ruta_imagen.stem + ".txt")
    if not txt.exists():
        return
    lineas_nuevas = []
    for linea in txt.read_text(encoding="utf-8").splitlines():
        partes = linea.split()
        if len(partes) == 5:
            partes[0] = str(int(nuevo_clase_id))
            lineas_nuevas.append(" ".join(partes))
    if lineas_nuevas:
        txt.write_text("\n".join(lineas_nuevas) + "\n", encoding="utf-8")


def limpiar_anotaciones():
    """Borra todas las anotaciones guardadas (para empezar de cero)."""
    if RUTA_ANOTACIONES.exists():
        shutil.rmtree(RUTA_ANOTACIONES)
    _asegurar_carpetas()


def cargar_etiquetas(por_defecto=None):
    """
    Devuelve la lista de etiquetas (clases) disponibles.

    Si el usuario ya creó etiquetas, se leen de etiquetas.json. Si no, se usan
    las del modelo base (por_defecto) para que siempre haya algo que elegir.
    """
    if RUTA_ETIQUETAS.exists():
        try:
            return json.loads(RUTA_ETIQUETAS.read_text(encoding="utf-8"))
        except Exception:
            pass
    return list(por_defecto) if por_defecto else []


def guardar_etiquetas(lista):
    """Guarda la lista de etiquetas en etiquetas.json."""
    _asegurar_carpetas()
    RUTA_ETIQUETAS.write_text(json.dumps(lista, ensure_ascii=False), encoding="utf-8")


def agregar_etiqueta(nombre, por_defecto=None):
    """
    Crea una etiqueta nueva (si no existe ya) y la deja disponible para reutilizar.

    Devuelve la lista actualizada de etiquetas.
    """
    lista = cargar_etiquetas(por_defecto)
    nombre = (nombre or "").strip()
    if nombre and nombre not in lista:
        lista.append(nombre)
        guardar_etiquetas(lista)
    return lista


def construir_data_yaml(nombres):
    """
    Crea el data.yaml del mini-dataset didáctico.

    Para simplificar, usamos las MISMAS imágenes como train y como validación
    (en un proyecto real serían conjuntos separados). Es suficiente para mostrar
    de forma didáctica cómo el modelo aprende de los ejemplos.
    """
    _asegurar_carpetas()
    datos = {
        "path": str(RUTA_ANOTACIONES.resolve()),
        "train": "images",
        "val": "images",
        "names": {i: nombre for i, nombre in enumerate(nombres)},
    }
    ruta_yaml = RUTA_ANOTACIONES / "data.yaml"
    with open(ruta_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(datos, f, allow_unicode=True, sort_keys=False)
    return ruta_yaml


def _hay_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _slug(texto):
    """Convierte un nombre en algo seguro para usar como nombre de archivo."""
    import re
    texto = re.sub(r"[^\w\-]+", "_", (texto or "").strip())
    return texto.strip("_")


def listar_modelos():
    """Lista los modelos entrenados guardados, del más nuevo al más viejo."""
    if not CARPETA_MODELOS.exists():
        return []
    modelos = [p for p in CARPETA_MODELOS.iterdir() if p.suffix == ".pt"]
    return sorted(modelos, key=lambda p: p.stat().st_mtime, reverse=True)


def reentrenar(nombres, epochs=20, imgsz=416, al_terminar_epoca=None, nombre=None):
    """
    Hace un reentrenamiento corto (fine-tuning) partiendo del modelo actual.

    - nombres: lista de clases (debe coincidir con las del modelo base).
    - epochs: cuántas pasadas dar sobre los ejemplos (pocas, para la demo).
    - imgsz: tamaño de imagen (más chico = más rápido, ideal sin GPU).
    - al_terminar_epoca: función opcional que recibe (epoca_actual, total) al
      terminar cada época. Sirve para actualizar una barra de progreso.

    Devuelve un dict con las rutas útiles:
        {"modelo": ..., "results_csv": ..., "run_dir": ...}
    """
    ejemplos = contar_ejemplos()
    if ejemplos == 0:
        raise ValueError(
            "No hay ejemplos anotados. Primero marca y guarda al menos una imagen."
        )

    construir_data_yaml(nombres)

    from ultralytics import YOLO

    # Partimos del modelo YA entrenado (transfer learning / fine-tuning): el
    # modelo no empieza de cero, sino que mejora sobre lo que ya sabía.
    modelo = YOLO(str(RUTA_MODELO))

    # Enganchamos un callback para avisar al frontend cuánto va avanzando.
    if al_terminar_epoca is not None:
        def _callback(trainer):
            # trainer.epoch es 0-indexado; sumamos 1 para mostrarlo natural.
            al_terminar_epoca(trainer.epoch + 1, trainer.epochs)

        modelo.add_callback("on_train_epoch_end", _callback)

    device = 0 if _hay_gpu() else "cpu"
    # Batch pequeño porque suele haber pocos ejemplos.
    batch = max(1, min(4, ejemplos))

    modelo.train(
        data=str(RUTA_ANOTACIONES / "data.yaml"),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(CARPETA_RUNS),
        name="exp",
        exist_ok=True,
        patience=0,          # no paramos antes de tiempo: queremos ver la curva
        verbose=False,
        plots=True,
    )

    # El mejor modelo queda en runs/reentrenamiento/exp/weights/best.pt.
    run_dir = CARPETA_RUNS / "exp"
    best = run_dir / "weights" / "best.pt"

    # Guardamos el modelo en el historial con un nombre único (el que puso el
    # usuario o una marca de fecha), para poder probarlo después.
    marca = time.strftime("%Y%m%d-%H%M%S")
    if nombre and nombre.strip():
        base = _slug(nombre)
        nombre_archivo = f"{base}.pt"
        if (CARPETA_MODELOS / nombre_archivo).exists():
            nombre_archivo = f"{base}_{marca}.pt"
    else:
        nombre_archivo = f"modelo_{marca}.pt"
    destino = CARPETA_MODELOS / nombre_archivo

    if best.exists():
        CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, destino)
        # Mantenemos también best_reentrenado.pt como "el último" (compatibilidad).
        RUTA_MODELO_REENTRENADO.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, RUTA_MODELO_REENTRENADO)

    return {
        "modelo": destino,
        "results_csv": run_dir / "results.csv",
        "run_dir": run_dir,
    }


if __name__ == "__main__":
    # Prueba manual rápida.
    print("Carpeta de anotaciones:", RUTA_ANOTACIONES)
    print("Ejemplos guardados:", contar_ejemplos())
    print("Clases del modelo:", nombres_del_modelo())
