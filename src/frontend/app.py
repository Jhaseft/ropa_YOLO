"""
Aplicación web (Streamlit) para detectar defectos en prendas de vestir.

Este archivo solo configura la página y enruta las dos secciones. La lógica vive
en módulos separados:
- comun.py            -> backend, cachés y helpers compartidos
- vista_usar_modelo.py -> sección "Usar el modelo" (detección)
- vista_entrenar.py   -> asistente de entrenamiento paso a paso
- compat_canvas.py    -> compatibilidad del lienzo con Streamlit 1.67

Uso:
    streamlit run src/frontend/app.py
"""

import streamlit as st

# set_page_config debe ser el primer comando de Streamlit.
st.set_page_config(page_title="Detección de defectos en prendas", page_icon="👕", layout="wide")

from comun import RUTA_MODELO
from vista_entrenar import seccion_ensenar
from vista_usar_modelo import seccion_detectar


def main():
    st.title("👕 Sistema de detección de defectos en prendas de vestir")
    st.write(
        "Proyecto de Inteligencia Artificial (visión por computadora) que usa "
        "YOLO para encontrar defectos como agujeros, manchas, costuras "
        "defectuosas o hilos sueltos, y da un veredicto de control de calidad."
    )

    # Si no hay modelo entrenado, avisamos y no seguimos.
    if not RUTA_MODELO.exists():
        st.warning(
            "⚠️ No se encontró el modelo entrenado (models/best.pt).\n\n"
            "Primero hay que entrenar el modelo:\n"
            "1. `python src/backend/descargar_dataset.py`\n"
            "2. `python src/backend/entrenar.py` (o usar el notebook de Colab)"
        )
        st.stop()

    # Si venimos de "probar este modelo", cambiamos de sección ANTES de crear el
    # radio (no se puede modificar su estado una vez instanciado).
    if st.session_state.pop("ir_a_usar_modelo", False):
        st.session_state["seccion_nav"] = "🔍 Usar el modelo"

    # La navegación vive en el sidebar: según lo elegido cambia el contenido.
    st.sidebar.header("Navegación")
    seccion = st.sidebar.radio(
        "¿Qué quieres hacer?",
        ["🔍 Usar el modelo", "🎓 Entrenar (paso a paso)"],
        label_visibility="collapsed",
        key="seccion_nav",
    )

    if seccion.startswith("🔍"):
        seccion_detectar()
    else:
        seccion_ensenar()


if __name__ == "__main__":
    main()
