# ==============================================================================
# APLICACIÓN GRADIO: PINTOR CON LA MANO (MEDIAPIPE HANDS)
# Lista para desplegar gratuitamente en Hugging Face Spaces (CPU Basic) o local.
# ==============================================================================

import tempfile
import threading
import cv2
import gradio as gr
import pandas as pd

from pintor_mano import (
    PintorConLaMano,
    crear_detector_manos,
)

# Detector compartido protegido con Lock para concurrencia segura en Gradio
_DETECTOR_LOCK = threading.Lock()
_DETECTOR = crear_detector_manos()


def procesar_camara(frame_rgb, pintor_estado):
    """Procesa cada fotograma de la cámara web enviado por Gradio."""
    if pintor_estado is None:
        pintor_estado = PintorConLaMano(ancho=640, alto=480)

    if frame_rgb is None:
        return None, "Esperando fotograma de la cámara...", pintor_estado

    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

    with _DETECTOR_LOCK:
        salida_bgr, info = pintor_estado.procesar_frame(frame_bgr, _DETECTOR)

    salida_rgb = cv2.cvtColor(salida_bgr, cv2.COLOR_BGR2RGB)
    estado_txt = (
        f"Calibrado: {'Sí' if info['calibrado'] else info['progreso_calibracion']} | "
        f"Modo: {info['modo']} | Herramienta: {info['herramienta']} ({info['grosor']}) | "
        f"Trazos en pila: {info['trazos_en_pila']} | Longitud: {info['longitud_total_px']} px"
    )
    return salida_rgb, estado_txt, pintor_estado


def accion_deshacer(pintor_estado):
    if pintor_estado is not None:
        pintor_estado.deshacer_ultimo_trazo()
    return pintor_estado


def accion_limpiar(pintor_estado):
    if pintor_estado is not None:
        pintor_estado.limpiar_lienzo()
    return pintor_estado


def accion_recalibrar(pintor_estado):
    if pintor_estado is not None:
        pintor_estado.reiniciar_calibracion()
    return pintor_estado


def accion_exportar(pintor_estado):
    """Exporta métricas numéricas a DataFrame y archivo JSON temporal (solo números)."""
    if pintor_estado is None:
        return None, pd.DataFrame()
    ruta_tmp = tempfile.NamedTemporaryFile(suffix=".json", prefix="metricas_pintor_", delete=False).name
    df, _, ruta = pintor_estado.exportar_metricas_json(ruta_tmp)
    return ruta, df.tail(15)


with gr.Blocks(title="Pintor con la Mano - MediaPipe (UTS)") as demo:
    gr.Markdown("# Pintor con la Mano (MediaPipe Hands · UTS)")
    gr.Markdown(
        "**Instrucciones:** "
        "1) Al iniciar, mantén la **mano abierta** para calibrar tu distancia. "
        "2) **Solo índice arriba**: dibujar (o borrar si está activo `BORRADOR`). "
        "3) **Índice + corazón arriba**: mover el cursor y elegir color/acción en la barra superior. "
        "4) **Puño**: pausar el trazo y guardarlo en la pila."
    )

    estado_sesion = gr.State(None)

    with gr.Row():
        camara_in = gr.Image(sources=["webcam"], type="numpy", label="Cámara web")
        lienzo_out = gr.Image(type="numpy", label="Lienzo en vivo")

    estado_box = gr.Textbox(label="Estado del sistema", interactive=False)

    with gr.Row():
        btn_deshacer = gr.Button("Deshacer trazo (Pila pop)")
        btn_limpiar = gr.Button("Limpiar lienzo")
        btn_recalibrar = gr.Button("Recalibrar mano")
        btn_exportar = gr.Button("Exportar métricas (DataFrame + JSON)")

    with gr.Row():
        archivo_json = gr.File(label="JSON de métricas (solo números)")
        tabla_df = gr.Dataframe(label="Últimas filas del DataFrame")

    camara_in.stream(
        fn=procesar_camara,
        inputs=[camara_in, estado_sesion],
        outputs=[lienzo_out, estado_box, estado_sesion],
        stream_every=0.1,
        time_limit=180,
    )

    btn_deshacer.click(accion_deshacer, inputs=estado_sesion, outputs=estado_sesion)
    btn_limpiar.click(accion_limpiar, inputs=estado_sesion, outputs=estado_sesion)
    btn_recalibrar.click(accion_recalibrar, inputs=estado_sesion, outputs=estado_sesion)
    btn_exportar.click(accion_exportar, inputs=estado_sesion, outputs=[archivo_json, tabla_df])


if __name__ == "__main__":
    demo.launch()
