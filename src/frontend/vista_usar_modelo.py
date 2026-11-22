"""
Sección "Usar el modelo": elegir un modelo (best.pt o uno entrenado) y usarlo
para detectar defectos subiendo una imagen o con la cámara.
"""

import streamlit as st
from PIL import Image

from comun import (
    RUTA_MODELO,
    cargar_detector,
    mostrar_resultados,
    opciones_modelos,
    slider_confianza,
)


def seccion_detectar():
    """Elegir un modelo y usarlo para detectar defectos."""
    st.subheader("🔍 Usar el modelo")

    # Selector de modelo EN EL SIDEBAR: best.pt (oficial) + los que entrenaste.
    st.sidebar.divider()
    st.sidebar.subheader("Modelo a usar")
    opciones = opciones_modelos()
    etiqueta = st.sidebar.selectbox(
        "Modelo", list(opciones.keys()), key="modelo_sel",
        label_visibility="collapsed",
    )
    pesos = opciones.get(etiqueta, str(RUTA_MODELO))

    st.info(f"Modelo activo: **{etiqueta}**")
    st.caption(
        "Sube una foto o usa la cámara para analizar una prenda y obtener el "
        "veredicto de control de calidad."
    )
    confianza = slider_confianza("conf_detectar")
    detector = cargar_detector(confianza, pesos=pesos)

    pestana_subir, pestana_camara = st.tabs(["📁 Subir imagen", "📷 Cámara"])

    with pestana_subir:
        archivo = st.file_uploader(
            "Sube una foto de la prenda", type=["jpg", "jpeg", "png", "webp"]
        )
        if archivo is not None:
            imagen = Image.open(archivo).convert("RGB")
            mostrar_resultados(detector, imagen)

    with pestana_camara:
        foto = st.camera_input("Toma una foto de la prenda")
        if foto is not None:
            imagen = Image.open(foto).convert("RGB")
            mostrar_resultados(detector, imagen)
