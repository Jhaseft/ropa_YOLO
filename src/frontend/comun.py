"""
Utilidades compartidas del frontend.

Centraliza el acceso al backend (detector, config, entrenamiento didáctico), las
funciones cacheadas y los helpers de interfaz que usan varias vistas.
"""

import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

# El frontend vive en src/frontend/, pero la lógica (detector, config) está en
# src/backend/. Agregamos esa carpeta al path para poder importarla.
RUTA_BACKEND = Path(__file__).resolve().parent.parent / "backend"
if str(RUTA_BACKEND) not in sys.path:
    sys.path.insert(0, str(RUTA_BACKEND))

import entrenar_didactico as ed  # noqa: E402
from config import CONFIG, RUTA_MODELO  # noqa: E402
from detector import DetectorDefectos  # noqa: E402

# Ancho (en píxeles) al que mostramos la imagen en el lienzo de anotación.
ANCHO_LIENZO = 460

# Cómo se identifica el modelo oficial (best.pt) en el selector de modelos.
ETIQUETA_BEST = "⭐ best.pt (modelo oficial)"


@st.cache_resource
def cargar_detector(confianza, pesos=None):
    """Carga un detector una sola vez (se re-crea si cambian confianza o pesos)."""
    return DetectorDefectos(pesos=pesos, confianza=confianza)


@st.cache_data
def obtener_clases():
    """Lista de clases del modelo (agujero, mancha, ...), en orden de índice."""
    return ed.nombres_del_modelo()


def slider_confianza(key):
    """Slider de confianza mínima, para mostrarlo dentro del panel al probar."""
    return st.slider(
        "Confianza mínima",
        min_value=0.05,
        max_value=0.95,
        value=float(CONFIG["inferencia"]["confianza_minima"]),
        step=0.05,
        help="Solo se muestran defectos con una confianza mayor o igual a este valor.",
        key=key,
    )


def etiquetas_actuales():
    """Etiquetas disponibles: las creadas por el usuario o, si no hay, las del modelo."""
    return ed.cargar_etiquetas(obtener_clases())


def label_modelo(ruta):
    """Etiqueta legible de un modelo entrenado: nombre + fecha."""
    fecha = datetime.fromtimestamp(ruta.stat().st_mtime)
    return f"🧪 {ruta.stem} · {fecha:%d/%m/%Y %H:%M}"


def opciones_modelos():
    """Diccionario {etiqueta: ruta} con best.pt (oficial) + los modelos entrenados."""
    opciones = {ETIQUETA_BEST: str(RUTA_MODELO)}
    for m in ed.listar_modelos():
        opciones[label_modelo(m)] = str(m)
    return opciones


def miniatura_cuadrada(imagen, lado=240, fondo=(32, 35, 40)):
    """Devuelve la imagen encajada en un cuadrado del mismo tamaño (grid uniforme)."""
    imagen = imagen.convert("RGB")
    ancho, alto = imagen.size
    escala = lado / max(ancho, alto)
    redimensionada = imagen.resize((max(1, int(ancho * escala)), max(1, int(alto * escala))))
    cuadro = Image.new("RGB", (lado, lado), fondo)
    cuadro.paste(
        redimensionada,
        ((lado - redimensionada.width) // 2, (lado - redimensionada.height) // 2),
    )
    return cuadro


def dibujar_cajas(imagen, cajas, clases):
    """Dibuja sobre la imagen las cajas marcadas (recuadro rojo + nombre)."""
    img = imagen.convert("RGB").copy()
    dibujo = ImageDraw.Draw(img)
    ancho, alto = img.size
    for c in cajas:
        bw = c["w"] * ancho
        bh = c["h"] * alto
        x1 = c["cx"] * ancho - bw / 2
        y1 = c["cy"] * alto - bh / 2
        dibujo.rectangle([x1, y1, x1 + bw, y1 + bh], outline=(255, 40, 40), width=3)
        nombre = clases[c["clase_id"]] if c["clase_id"] < len(clases) else str(c["clase_id"])
        dibujo.text((x1 + 4, y1 + 4), nombre, fill=(255, 40, 40))
    return img


def mostrar_resultados(detector, imagen):
    """Ejecuta la detección y pinta los resultados en la interfaz."""
    imagen_anotada, defectos, veredicto = detector.detectar(imagen)

    # Imagen original y anotada lado a lado.
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Imagen original")
        st.image(imagen, width="stretch")
    with col2:
        st.subheader("Defectos detectados")
        st.image(imagen_anotada, width="stretch")

    # Veredicto con color (verde = aprobada, rojo = rechazada).
    if veredicto == "APROBADA":
        st.success(f"✅ Veredicto: {veredicto} (no se detectaron defectos)")
    else:
        st.error(f"❌ Veredicto: {veredicto} ({len(defectos)} defecto(s) detectado(s))")

    if defectos:
        # Tabla de defectos detectados.
        st.subheader("Detalle de defectos")
        tabla = pd.DataFrame([
            {
                "Clase": d["clase"],
                "Confianza": f"{d['confianza']:.2%}",
                "Caja (x1, y1, x2, y2)": d["caja"],
            }
            for d in defectos
        ])
        st.dataframe(tabla, width="stretch")

        # Conteo por tipo de defecto.
        st.subheader("Conteo por tipo")
        conteo = Counter(d["clase"] for d in defectos)
        st.bar_chart(pd.Series(conteo, name="cantidad"))
