"""
Sección "Entrenar (paso a paso)": asistente didáctico para enseñarle al modelo.

Paso 1: subir varias fotos y marcar el defecto en cada una (anotación supervisada).
Paso 2: reentrenar (fine-tuning) y ver la curva de pérdida. El modelo se guarda
        en el historial y luego se prueba en "Usar el modelo".
"""

from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from comun import (
    ANCHO_LIENZO,
    dibujar_cajas,
    ed,
    etiquetas_actuales,
    label_modelo,
    miniatura_cuadrada,
    obtener_clases,
)
from compat_canvas import CANVAS_DISPONIBLE, st_canvas


def _cajas_del_lienzo(objetos, ancho_lienzo, alto_lienzo, clase_id):
    """
    Convierte los recuadros dibujados en el lienzo a cajas en formato YOLO.

    Las coordenadas del lienzo están en píxeles de la imagen MOSTRADA. Como la
    imagen mostrada es proporcional a la original, podemos normalizar (0-1)
    directamente dividiendo por el tamaño del lienzo: el valor normalizado es el
    mismo que con la imagen original.
    """
    cajas = []
    for obj in objetos:
        if obj.get("type") != "rect":
            continue
        # Ancho/alto reales del recuadro (el usuario pudo redimensionarlo).
        w_disp = obj["width"] * obj.get("scaleX", 1)
        h_disp = obj["height"] * obj.get("scaleY", 1)
        x1 = obj["left"]
        y1 = obj["top"]
        cajas.append({
            "clase_id": clase_id,
            "cx": (x1 + w_disp / 2) / ancho_lienzo,
            "cy": (y1 + h_disp / 2) / alto_lienzo,
            "w": w_disp / ancho_lienzo,
            "h": h_disp / alto_lienzo,
        })
    return cajas


def _reiniciar_lienzo():
    """Cambia el 'nonce' para forzar un lienzo/uploader limpios en el próximo run."""
    st.session_state["anotar_nonce"] = st.session_state.get("anotar_nonce", 0) + 1


def _css_uploader_mas():
    """CSS: el uploader se ve como un recuadro punteado con un '+' grande al centro."""
    st.markdown(
        """
        <style>
        [data-testid="stFileUploaderDropzone"] {
            border: 2px dashed #4a7fff;
            border-radius: 16px;
            background: rgba(74, 127, 255, 0.06);
            min-height: 300px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        /* Ocultamos el texto de ayuda por defecto. */
        [data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
        /* El botón "Browse files" se convierte en un '+' grande clicable. */
        [data-testid="stFileUploaderDropzone"] button {
            font-size: 0;
            border: none;
            background: transparent;
            box-shadow: none;
        }
        [data-testid="stFileUploaderDropzone"] button::after {
            content: "+";
            font-size: 90px;
            line-height: 90px;
            color: #4a7fff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _css_ocultar_uploader():
    """CSS: oculta el widget de subida (mantiene el archivo en memoria) para mostrar el lienzo."""
    st.markdown(
        "<style>[data-testid=\"stFileUploader\"] { display: none; }</style>",
        unsafe_allow_html=True,
    )


def _panel_subir_marcar(clases):
    """Columna izquierda: subir varias fotos y marcar el defecto una por una."""
    nonce = st.session_state.get("anotar_nonce", 0)
    archivos = st.file_uploader(
        "Fotos de la prenda",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"up_{nonce}",
        label_visibility="collapsed",
        accept_multiple_files=True,
    )

    if not archivos:
        # Recuadro punteado con '+': admite VARIAS fotos de una vez.
        _css_uploader_mas()
        return

    # Ocultamos el uploader y anotamos las fotos una por una, rápido.
    _css_ocultar_uploader()
    total = len(archivos)
    idx = min(st.session_state.get("pend_idx", 0), total - 1)
    archivo = archivos[idx]

    st.progress(idx / total, text=f"Foto {idx + 1} de {total}")

    imagen = Image.open(archivo).convert("RGB")
    ancho_orig, alto_orig = imagen.size
    escala = ANCHO_LIENZO / ancho_orig
    ancho_lienzo = ANCHO_LIENZO
    alto_lienzo = int(alto_orig * escala)
    imagen_lienzo = imagen.resize((ancho_lienzo, alto_lienzo))

    clase = st.selectbox("Tipo de defecto", clases, key=f"clase_{nonce}")
    with st.expander("➕ Crear una etiqueta nueva (reutilizable)"):
        nueva = st.text_input(
            "Nombre del defecto", key=f"nueva_{nonce}",
            placeholder="ej. mancha, roto, hilo suelto...",
        )
        if st.button("Crear etiqueta", key=f"crear_{nonce}"):
            if nueva.strip():
                ed.agregar_etiqueta(nueva, obtener_clases())
                st.rerun()
            else:
                st.warning("Escribe un nombre para la etiqueta.")
    clase_id = clases.index(clase)

    resultado_lienzo = st_canvas(
        fill_color="rgba(255, 0, 0, 0.2)",
        stroke_width=2,
        stroke_color="#FF0000",
        background_image=imagen_lienzo,
        update_streamlit=True,
        height=alto_lienzo,
        width=ancho_lienzo,
        drawing_mode="rect",
        key=f"canvas_{nonce}_{idx}",
    )

    objetos = []
    if resultado_lienzo.json_data is not None:
        objetos = resultado_lienzo.json_data.get("objects", [])
    cajas = _cajas_del_lienzo(objetos, ancho_lienzo, alto_lienzo, clase_id)

    def _avanzar():
        # Pasa a la siguiente foto; si era la última, limpia para subir otro lote.
        if idx + 1 >= total:
            st.session_state["pend_idx"] = 0
            _reiniciar_lienzo()
        else:
            st.session_state["pend_idx"] = idx + 1

    col_conf, col_skip = st.columns([2, 1])
    with col_conf:
        if st.button(
            "✓ Confirmar y siguiente", type="primary",
            disabled=not cajas, key=f"add_{nonce}_{idx}", width="stretch",
        ):
            ed.guardar_anotacion(imagen, cajas)
            _avanzar()
            st.rerun()
    with col_skip:
        if st.button("Saltar ⤼", key=f"skip_{nonce}_{idx}", width="stretch"):
            _avanzar()
            st.rerun()


def _panel_lista(clases):
    """Columna derecha: imágenes agregadas, agrupadas por categoría."""
    ejemplos = ed.resumen_ejemplos()

    # Agrupamos cada imagen bajo su(s) etiqueta(s).
    grupos = {nombre: [] for nombre in clases}
    for ej in ejemplos:
        nombres_ej = sorted({
            clases[c["clase_id"]]
            for c in ej["cajas"] if c["clase_id"] < len(clases)
        })
        for nombre in nombres_ej:
            grupos.setdefault(nombre, []).append(ej)

    if not clases:
        st.caption("Crea una etiqueta para empezar.")

    # Una sección por categoría: encabezado + su grid de miniaturas.
    for nombre, items in grupos.items():
        st.markdown(f"**🏷️ {nombre}** · {len(items)}")
        if not items:
            st.caption("— sin fotos aún —")
            st.divider()
            continue

        mover_nonce = st.session_state.get("mover_nonce", 0)
        otras = [c for c in clases if c != nombre]
        columnas_por_fila = 3
        for i in range(0, len(items), columnas_por_fila):
            fila = items[i:i + columnas_por_fila]
            cols = st.columns(columnas_por_fila)
            for col, ej in zip(cols, fila):
                with col:
                    imagen = Image.open(ej["imagen"]).convert("RGB")
                    preview = dibujar_cajas(imagen, ej["cajas"], clases)
                    st.image(miniatura_cuadrada(preview), width="stretch")

                    # Selector para mover la imagen a otra categoría.
                    if otras:
                        destino = st.selectbox(
                            "Mover a",
                            ["⤷ mover a…"] + otras,
                            key=f"mv_{mover_nonce}_{ej['imagen'].name}",
                            label_visibility="collapsed",
                        )
                        if destino != "⤷ mover a…":
                            ed.cambiar_etiqueta(ej["imagen"], clases.index(destino))
                            st.session_state["mover_nonce"] = mover_nonce + 1
                            st.rerun()

                    if st.button(
                        "🗑️", key=f"del_{nombre}_{ej['imagen'].name}",
                        help="Quitar", width="stretch",
                    ):
                        ed.quitar_ejemplo(ej["imagen"])
                        st.rerun()
        st.divider()


def paso1_subir_marcar(clases):
    """Paso 1: dos recuadros — izquierda subir+marcar (con '+'), derecha la lista."""
    if not CANVAS_DISPONIBLE:
        st.error(
            "Falta la librería del lienzo. Instálala con:\n\n"
            "`pip install streamlit-drawable-canvas==0.9.3`"
        )
        return

    col_izq, col_der = st.columns(2)
    with col_izq:
        _panel_subir_marcar(clases)
    with col_der:
        _panel_lista(clases)

    # ---- Navegación ----
    st.divider()
    total = ed.contar_ejemplos()
    col_a, col_b = st.columns([1, 1])
    with col_a:
        if st.button("🗑️ Empezar de nuevo"):
            ed.limpiar_anotaciones()
            _reiniciar_lienzo()
            st.rerun()
    with col_b:
        if st.button(
            f"Siguiente ▶  (entrenar con {total})",
            type="primary", disabled=total == 0,
        ):
            st.session_state["paso_entrenar"] = 2
            st.rerun()


def paso2_entrenar(clases):
    """Paso 2: con las imágenes marcadas, entrenar y ver la curva de pérdida."""
    st.subheader("Paso 2 · Entrenar el modelo")
    n = ed.contar_ejemplos()
    st.write(f"Se entrenará con las **{n}** imágen(es) que marcaste en el Paso 1.")
    st.caption(
        "El modelo parte de lo que ya sabía y aprende de tus ejemplos. En CPU "
        "tarda unos minutos; con GPU es casi instantáneo."
    )
    epocas = st.slider("Épocas (pasadas sobre los ejemplos)", 5, 50, 20, step=5)
    nombre_modelo = st.text_input(
        "Nombre del modelo (opcional)",
        placeholder="ej. modelo_manchas_v1 — si lo dejas vacío usa la fecha",
    )

    col_atras, col_entrenar = st.columns([1, 2])
    with col_atras:
        if st.button("◀ Atrás"):
            st.session_state["paso_entrenar"] = 1
            st.rerun()
    with col_entrenar:
        entrenar_click = st.button(
            "🚀 Empezar entrenamiento", type="primary", disabled=n == 0
        )

    if entrenar_click:
        barra = st.progress(0.0, text="Preparando el entrenamiento...")

        def al_terminar_epoca(epoca, total):
            barra.progress(epoca / total, text=f"Entrenando... época {epoca}/{total}")

        with st.spinner("Entrenando el modelo..."):
            resultado = ed.reentrenar(
                clases, epochs=epocas, al_terminar_epoca=al_terminar_epoca,
                nombre=nombre_modelo,
            )
        barra.progress(1.0, text="¡Entrenamiento terminado!")
        st.session_state["entrenado"] = True
        st.session_state["ultimo_modelo"] = str(resultado["modelo"])
        st.success(
            f"✅ Entrenamiento terminado. Modelo guardado como **{resultado['modelo'].name}**."
        )

        # Curva de pérdida como evidencia de aprendizaje.
        csv = resultado["results_csv"]
        if csv.exists():
            df = pd.read_csv(csv)
            df.columns = df.columns.str.strip()
            columnas_loss = [c for c in df.columns if c.startswith("train/") and "loss" in c]
            if columnas_loss:
                st.markdown("**Curva de pérdida (loss)** — si baja, está aprendiendo:")
                st.line_chart(df[columnas_loss])

    if st.session_state.get("entrenado"):
        if st.button("▶ Probar este modelo en 'Usar el modelo'", type="primary"):
            ultimo = st.session_state.get("ultimo_modelo")
            if ultimo:
                # Precargamos el modelo recién entrenado en el selector del sidebar.
                st.session_state["modelo_sel"] = label_modelo(Path(ultimo))
            # No tocamos 'seccion_nav' aquí (el radio ya existe): dejamos una
            # bandera que main() aplica ANTES de crear el radio.
            st.session_state["ir_a_usar_modelo"] = True
            st.rerun()


def seccion_ensenar():
    """Asistente de entrenamiento paso a paso (anotar → entrenar)."""
    st.write(
        "Entrena el modelo **paso a paso**. YOLO es una red neuronal "
        "**convolucional (CNN)** y aquí usamos **aprendizaje supervisado**: tú le "
        "das ejemplos con la respuesta correcta y el modelo ajusta sus pesos. "
        "Al terminar, lo pruebas en **🔍 Usar el modelo**."
    )

    clases = etiquetas_actuales()
    paso = st.session_state.setdefault("paso_entrenar", 1)

    # Indicador de progreso del asistente (resalta el paso actual).
    etiquetas = {1: "1️⃣ Subir y marcar", 2: "2️⃣ Entrenar"}
    cabecera = "  →  ".join(
        f"**{texto}**" if numero == paso else texto
        for numero, texto in etiquetas.items()
    )
    st.markdown("### " + cabecera)
    st.divider()

    if paso == 1:
        paso1_subir_marcar(clases)
    else:
        paso2_entrenar(clases)
