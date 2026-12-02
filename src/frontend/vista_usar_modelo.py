"""
Sección "Usar el modelo": elegir un modelo (best.pt o uno entrenado) y usarlo
para detectar defectos subiendo una imagen o en tiempo real con la cámara.
"""

import cv2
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
        "Sube una foto o usa la cámara en tiempo real para analizar una prenda y "
        "obtener el veredicto de control de calidad."
    )
    confianza = slider_confianza("conf_detectar")
    detector = cargar_detector(confianza, pesos=pesos)

    pestana_subir, pestana_tiempo_real = st.tabs(["📁 Subir imagen", "🎥 Tiempo real"])

    with pestana_subir:
        archivo = st.file_uploader(
            "Sube una foto de la prenda", type=["jpg", "jpeg", "png", "webp"]
        )
        if archivo is not None:
            imagen = Image.open(archivo).convert("RGB")
            mostrar_resultados(detector, imagen)

    with pestana_tiempo_real:
        seccion_tiempo_real(detector)


def seccion_tiempo_real(detector):
    """Detección en vivo: lee la cámara en un bucle y muestra el veredicto.

    El bucle actualiza SOLO los recuadros de vídeo y estado (con `st.empty()`),
    sin recargar la página, por eso la imagen no parpadea. Para detenerlo
    aprovechamos que Streamlit interrumpe el script en curso cuando el usuario
    cambia un widget: al desmarcar la casilla, el bucle se corta y la siguiente
    pasada entra por la rama de "cámara apagada", donde liberamos la cámara.
    """
    st.caption(
        "Detección en vivo usando la cámara de este equipo. Marca la casilla para "
        "empezar y desmárcala para detener."
    )
    activo = st.checkbox("🎥 Activar cámara en tiempo real", key="tr_activo")
    ancho = st.slider(
        "Tamaño de la imagen (px)", min_value=320, max_value=720, value=480, step=40,
        key="tr_ancho", help="Reduce el tamaño si la cámara no entra en pantalla.",
    )

    marco_video = st.empty()
    marco_estado = st.empty()

    if not activo:
        # Cámara apagada: liberamos el recurso si quedó abierto.
        cap = st.session_state.pop("tr_cap", None)
        if cap is not None:
            cap.release()
        marco_video.info("📴 Cámara apagada. Activa la casilla para empezar.")
        return

    # Reutilizamos la misma captura entre reruns (abrirla cada vez es lento).
    cap = st.session_state.get("tr_cap")
    if cap is None:
        # CAP_DSHOW evita demoras al abrir la cámara en Windows.
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        st.session_state["tr_cap"] = cap

    if not cap.isOpened():
        marco_estado.error("⚠️ No se pudo abrir la cámara (¿está en uso por otra app?).")
        return

    # Bucle de vídeo: corre hasta que desmarques la casilla (Streamlit lo corta).
    while True:
        ok, frame = cap.read()
        if not ok:
            marco_estado.error("⚠️ No se pudo leer el frame de la cámara.")
            break

        # OpenCV entrega BGR; el detector espera RGB.
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        anotada, defectos, veredicto = detector.detectar(frame_rgb)

        marco_video.image(anotada, channels="RGB", width=ancho)
        if veredicto == "APROBADA":
            marco_estado.success("✅ Veredicto: APROBADA (no se detectaron defectos)")
        else:
            marco_estado.error(
                f"❌ Veredicto: RECHAZADA ({len(defectos)} defecto(s) detectado(s))"
            )
