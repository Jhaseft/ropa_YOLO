"""
Compatibilidad de streamlit-drawable-canvas con Streamlit 1.67.

Streamlit 1.67 movió/cambió streamlit.elements.image.image_to_url, la función
que el lienzo usa para pintar la imagen de fondo. La reponemos delegando en la
función real (ahora en elements.lib.image_utils, con una firma distinta que usa
LayoutConfig) para que la imagen se sirva como URL /media/... real.

Expone:
- st_canvas: el componente del lienzo (o None si la librería no está instalada).
- CANVAS_DISPONIBLE: True si el lienzo se pudo cargar.
"""

import streamlit.elements.image as _st_image

if not hasattr(_st_image, "image_to_url"):
    from streamlit.elements.lib.image_utils import image_to_url as _image_to_url_real
    from streamlit.elements.lib.layout_utils import LayoutConfig as _LayoutConfig

    def _image_to_url(image, width=-1, clamp=False, channels="RGB",
                      output_format="PNG", image_id=""):
        # El lienzo ya redimensionó la imagen, así que usamos su tamaño natural
        # (width="content") y dejamos que Streamlit la sirva por el MediaFileManager.
        return _image_to_url_real(
            image, _LayoutConfig(width="content"), clamp, channels, output_format, image_id
        )

    _st_image.image_to_url = _image_to_url

# La librería del lienzo es opcional: si no está, avisamos en vez de romper la app.
try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_DISPONIBLE = True
except Exception:
    st_canvas = None
    CANVAS_DISPONIBLE = False
