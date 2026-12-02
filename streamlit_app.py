# ==============================================================================
# APLICACIÓN STREAMLIT: PINTOR CON LA MANO (MEDIAPIPE HANDS)
# Despliegue gratuito en Streamlit Community Cloud usando streamlit-webrtc.
# ==============================================================================

import json
import threading
import av
import cv2
import pandas as pd
import streamlit as st
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer

from pintor_mano import (
    VOLTEAR_HORIZONTAL,
    PintorConLaMano,
    crear_detector_manos,
    resolver_ruta_modelo,
)

RTC_CONFIGURATION = RTCConfiguration(
    {
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]},
            {"urls": ["stun:stun1.l.google.com:19302"]},
            {"urls": ["stun:stun.cloudflare.com:3478"]},
        ]
    }
)


@st.cache_resource
def obtener_ruta_modelo_cacheada() -> str:
    """Descarga y valida hand_landmarker.task antes de iniciar WebRTC (evita timeout de 10s)."""
    return resolver_ruta_modelo()


RUTA_MODELO = obtener_ruta_modelo_cacheada()


class PintorVideoProcessor:
    """Procesa los fotogramas WebRTC de la cámara web usando PintorConLaMano."""

    def __init__(self):
        self.lock = threading.Lock()
        self.pintor = PintorConLaMano(ancho=640, alto=480)
        self.detector = crear_detector_manos(RUTA_MODELO)
        self.ultimo_resumen = {}

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        if VOLTEAR_HORIZONTAL:
            img_bgr = cv2.flip(img_bgr, 1)

        with self.lock:
            salida_bgr, info = self.pintor.procesar_frame(img_bgr, self.detector)
            self.ultimo_resumen = info

        return av.VideoFrame.from_ndarray(salida_bgr, format="bgr24")


st.set_page_config(page_title="Pintor con la Mano - MediaPipe (UTS)", layout="wide")
st.title("Pintor con la Mano (MediaPipe Hands · UTS)")
st.markdown(
    "**Controles con la mano:** "
    "1) **Inicio**: mantén la **mano abierta** para calibrar tu distancia. "
    "2) **Solo índice arriba**: dibujar (o borrar si elegiste `BORRADOR`). "
    "3) **Índice + corazón arriba**: mover el cursor y elegir color/acción en la barra superior. "
    "4) **Puño**: pausar el trazo."
)

col_video, col_controles = st.columns([2, 1])

with col_video:
    ctx = webrtc_streamer(
        key="pintor-mano-webrtc",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_processor_factory=PintorVideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

with col_controles:
    st.subheader("Acciones rápidas")
    if ctx.video_processor is not None:
        proc = ctx.video_processor
        if st.button("Deshacer trazo (Pila pop)", use_container_width=True):
            with proc.lock:
                proc.pintor.deshacer_ultimo_trazo()

        if st.button("Limpiar lienzo", use_container_width=True):
            with proc.lock:
                proc.pintor.limpiar_lienzo()

        if st.button("Recalibrar mano", use_container_width=True):
            with proc.lock:
                proc.pintor.reiniciar_calibracion()

        st.divider()
        st.subheader("Métricas numéricas (Privacidad)")
        if st.button("Actualizar DataFrame y JSON", use_container_width=True):
            with proc.lock:
                df, resumen = proc.pintor.construir_dataframe_y_resumen()
            st.session_state["df_pintor"] = df
            st.session_state["resumen_pintor"] = resumen
    else:
        st.info("Presiona **START** en el recuadro de video y permite el acceso a la cámara.")

if "resumen_pintor" in st.session_state and st.session_state["resumen_pintor"]:
    resumen = st.session_state["resumen_pintor"]
    df = st.session_state["df_pintor"]

    st.subheader("Resumen numérico de la sesión")
    st.json(resumen)

    if isinstance(df, pd.DataFrame) and not df.empty:
        st.subheader("Vista previa del DataFrame (últimos 15 registros)")
        st.dataframe(df.tail(15), use_container_width=True)

        payload_json = json.dumps(
            {
                "resumen_numerico": resumen,
                "fotogramas": df.to_dict(orient="records"),
            },
            ensure_ascii=False,
            indent=2,
        )
        st.download_button(
            label="Descargar métricas (.json, solo números)",
            data=payload_json,
            file_name="metricas_pintor_mano.json",
            mime="application/json",
        )
