# ==============================================================================
# TERCER PARCIAL: PINTOR CON LA MANO (MEDIAPIPE HANDS)
# Estructura de Datos · TSI503 · Unidades Tecnológicas de Santander (UTS)
# Docente: Yuli Andrea Álvarez Pizarro
# Proyecto asignado (Cédula terminada en 4): Pintor con la mano (Manos)
# ==============================================================================
#
# ESTRUCTURAS DE DATOS UTILIZADAS Y SU JUSTIFICACIÓN:
#   1. Cola de tamaño fijo (collections.deque con maxlen):
#      - Almacena la ventana deslizante de las últimas posiciones (x, y) de la
#        punta del índice (landmark 8). Permite calcular un promedio móvil en
#        tiempo O(1) para suavizar el temblor natural de la mano sin que la
#        memoria crezca indefinidamente.
#   2. Pila / Stack (list usando .append() y .pop() bajo política LIFO):
#      - Almacena el historial de trazos dibujados. Cada trazo terminado se
#        apila con append() y la acción "Deshacer" retira el último trazo con
#        pop() (el último trazo dibujado es el primero en borrarse).
#   3. Diccionario (dict):
#      - Mapea los nombres de colores/herramientas (PALETA_COLORES) y los
#        modos/gestos (MODOS_GESTO, CODIGOS_MODO, CODIGOS_COLOR) a sus
#        propiedades y códigos numéricos en tiempo promedio O(1), evitando
#        cadenas rígidas de condicionales.
#   4. Lista (list) de registros numéricos:
#      - Guarda cronológicamente las métricas estrictamente numéricas de cada
#        fotograma para construir el DataFrame de pandas y exportar a JSON
#        (sin almacenar nunca imágenes ni video).
# ==============================================================================

import json
import math
import os
import time
import urllib.request
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==============================================================================
# SECCIÓN 1: CONSTANTES DE CONFIGURACIÓN Y UMBRALES (GENERALIZACIÓN)
# ==============================================================================

# Modelo oficial HandLandmarker de MediaPipe Tasks
URL_MODELO = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
NOMBRE_MODELO = "hand_landmarker.task"

# Parámetros del detector MediaPipe
MAX_MANOS = 1
CONFIANZA_MINIMA_DETECCION = 0.55
CONFIANZA_MINIMA_PRESENCIA = 0.55
CONFIANZA_MINIMA_SEGUIMIENTO = 0.55

# Cámara local OpenCV
INDICE_CAMARA = 0
ANCHO_DEFECTO = 640
ALTO_DEFECTO = 480
VOLTEAR_HORIZONTAL = True

# Calibración inicial (funciona con cualquier persona y a cualquier distancia)
FRAMES_CALIBRACION = 25
MIN_TAMANO_PALMA_NORM = 0.04
MAX_TAMANO_PALMA_NORM = 0.65

# Umbrales proporcionales al tamaño de la palma (independientes de la distancia)
FACTOR_EXTENSION_DEDO = 0.055     # Diferencia mínima (PIP.y - TIP.y) / palma
FACTOR_PULGAR_EXTENDIDO = 1.10    # Relación distancia(4,17) / distancia(3,17)
FACTOR_MIN_MOVIMIENTO = 0.035     # Desplazamiento mínimo para registrar punto
FACTOR_SALTO_TRAZO = 0.75         # Salto máximo en 1 fotograma antes de cortar trazo
FACTOR_RADIO_PUNTERO = 0.14       # Radio visual del cursor respecto a la palma
RADIO_PUNTERO_MIN = 6
RADIO_PUNTERO_MAX = 18

# Suavizado con cola FIFO (deque)
TAMANO_VENTANA_SUAVIZADO = 5

# Interfaz de barra superior e interacción sin clics accidentales
PROPORCION_BARRA_SUPERIOR = 0.13
FRAMES_CONFIRMACION_BOTON = 7
FRAMES_COOLDOWN_ACCION = 15

# Conexiones anatómicas de la mano (21 puntos)
CONEXIONES_MANO: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# Parejas (punta, articulación PIP) para los 4 dedos largos
DEDOS_PIP: List[Tuple[int, int]] = [
    (8, 6),    # Índice
    (12, 10),  # Corazón
    (16, 14),  # Anular
    (20, 18),  # Meñique
]

# Niveles de grosor del pincel (píxeles base escalables)
GROSORES_DISPONIBLES: List[Tuple[str, int]] = [
    ("Fino", 4),
    ("Medio", 8),
    ("Grueso", 14),
]

# Diccionario de colores de la paleta en formato BGR (OpenCV)
PALETA_COLORES: Dict[str, Tuple[int, int, int]] = {
    "ROJO": (50, 50, 240),
    "AZUL": (245, 130, 30),
    "VERDE": (60, 200, 70),
    "AMARILLO": (40, 225, 245),
    "MORADO": (220, 65, 180),
    "BORRADOR": (0, 0, 0),
}

# Orden de los botones en la barra superior
BOTONES_BARRA: List[str] = [
    "ROJO",
    "AZUL",
    "VERDE",
    "AMARILLO",
    "MORADO",
    "BORRADOR",
    "GROSOR",
    "DESHACER",
    "LIMPIAR",
]

# Diccionario que mapea códigos numéricos a cada color/herramienta (solo números en métricas)
CODIGOS_COLOR: Dict[str, int] = {
    "ROJO": 1,
    "AZUL": 2,
    "VERDE": 3,
    "AMARILLO": 4,
    "MORADO": 5,
    "BORRADOR": 0,
}

# Diccionario que mapea códigos numéricos a cada modo de interacción
CODIGOS_MODO: Dict[str, int] = {
    "sin_mano": 0,
    "calibrando": 1,
    "pausa": 2,
    "seleccion": 3,
    "dibujar": 4,
    "borrador": 5,
}

# Diccionario descriptivo de los modos de gesto para el HUD en pantalla
DESCRIPCION_MODOS: Dict[str, str] = {
    "dibujar": "Indice arriba: DIBUJANDO",
    "borrador": "Indice arriba: BORRANDO",
    "seleccion": "Indice + Corazon: SELECCION / MOVER",
    "pausa": "Puno / otros gestos: PAUSA",
    "calibrando": "Mantenga mano abierta: CALIBRANDO",
    "sin_mano": "Muestre una mano frente a la camara",
}

ARCHIVO_JSON_POR_DEFECTO = "metricas_pintor_mano.json"


# ==============================================================================
# SECCIÓN 2: UTILIDADES DEL MODELO Y GEOMETRÍA DE LA MANO
# ==============================================================================

def resolver_ruta_modelo(ruta_preferida: Optional[str] = None) -> str:
    """Busca hand_landmarker.task en rutas locales conocidas o lo descarga."""
    candidatos = []
    if ruta_preferida:
        candidatos.append(ruta_preferida)

    dir_actual = os.path.dirname(os.path.abspath(__file__))
    candidatos.extend([
        os.path.join(dir_actual, NOMBRE_MODELO),
        os.path.join(os.getcwd(), NOMBRE_MODELO),
        os.path.join(os.path.dirname(dir_actual), "Proyecto_mediapipe", NOMBRE_MODELO),
    ])

    for ruta in candidatos:
        if os.path.exists(ruta):
            return ruta

    destino = ruta_preferida or os.path.join(dir_actual, NOMBRE_MODELO)
    print(f"[*] Descargando modelo MediaPipe en '{destino}'...")
    urllib.request.urlretrieve(URL_MODELO, destino)
    print("[OK] Modelo descargado correctamente.")
    return destino


def crear_detector_manos(ruta_modelo: Optional[str] = None) -> vision.HandLandmarker:
    """Construye e inicializa el objeto HandLandmarker con las constantes globales."""
    ruta_valida = resolver_ruta_modelo(ruta_modelo)
    base_options = python.BaseOptions(model_asset_path=ruta_valida)
    opciones = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=MAX_MANOS,
        min_hand_detection_confidence=CONFIANZA_MINIMA_DETECCION,
        min_hand_presence_confidence=CONFIANZA_MINIMA_PRESENCIA,
        min_tracking_confidence=CONFIANZA_MINIMA_SEGUIMIENTO,
    )
    return vision.HandLandmarker.create_from_options(opciones)


def calcular_tamano_palma(landmarks) -> float:
    """Calcula la distancia euclidiana normalizada entre muñeca (0) y nudillo medio (9)."""
    dx = landmarks[9].x - landmarks[0].x
    dy = landmarks[9].y - landmarks[0].y
    return float(math.hypot(dx, dy))


def detectar_dedos_levantados(landmarks, tamano_palma: float) -> List[bool]:
    """
    Evalúa qué dedos están levantados usando un umbral proporcional al tamaño
    de la palma para que funcione con cualquier persona y a cualquier distancia.
    Retorna: [pulgar, índice, corazón, anular, meñique].
    """
    escala = max(tamano_palma, MIN_TAMANO_PALMA_NORM)
    umbral_y = escala * FACTOR_EXTENSION_DEDO

    # Pulgar: comparación de distancias respecto a la base del meñique (17)
    dist_punta = math.hypot(landmarks[4].x - landmarks[17].x, landmarks[4].y - landmarks[17].y)
    dist_ip = math.hypot(landmarks[3].x - landmarks[17].x, landmarks[3].y - landmarks[17].y)
    pulgar_arriba = dist_punta > (dist_ip * FACTOR_PULGAR_EXTENDIDO)

    estados = [pulgar_arriba]
    for punta, pip in DEDOS_PIP:
        estados.append((landmarks[pip].y - landmarks[punta].y) > umbral_y)
    return estados


def clasificar_modo_pintor(estados_dedos: List[bool], herramienta_actual: str) -> str:
    """
    Traduce el estado de los dedos al modo de operación del pintor:
    - Solo índice arriba -> 'dibujar' (o 'borrador' si está activo el borrador)
    - Índice y corazón arriba (anular y meñique abajo) -> 'seleccion'
    - Cualquier otro gesto (ej. puño o mano abierta) -> 'pausa'
    """
    _, indice, corazon, anular, menique = estados_dedos

    if indice and not corazon and not anular and not menique:
        return "borrador" if herramienta_actual == "BORRADOR" else "dibujar"

    if indice and corazon and not anular and not menique:
        return "seleccion"

    return "pausa"


# ==============================================================================
# SECCIÓN 3: CLASE PRINCIPAL DEL PINTOR CON LA MANO
# ==============================================================================

class PintorConLaMano:
    """Motor del Pintor con la Mano con calibración, estructuras de datos y métricas."""

    def __init__(self, ancho: int = ANCHO_DEFECTO, alto: int = ALTO_DEFECTO):
        self.ancho = ancho
        self.alto = alto

        # Lienzo donde se dibujan los trazos (fondo negro para superponer con máscara)
        self.lienzo = np.zeros((self.alto, self.ancho, 3), dtype=np.uint8)

        # 1. Cola de tamaño fijo (deque) para suavizar la punta del índice
        self.cola_x: deque = deque(maxlen=TAMANO_VENTANA_SUAVIZADO)
        self.cola_y: deque = deque(maxlen=TAMANO_VENTANA_SUAVIZADO)

        # 2. Pila / Stack (LIFO) de trazos terminados para la función Deshacer
        #    Cada elemento es un dict con color_bgr, grosor y lista de puntos (x, y)
        self.pila_trazos: List[Dict] = []
        self.trazo_actual: Optional[Dict] = None

        # 3. Lista de registros numéricos de la sesión (solo números)
        self.metricas_sesion: List[Dict[str, float]] = []

        # 4. Diccionario contador de fotogramas por modo
        self.conteo_modos: Dict[str, int] = {m: 0 for m in CODIGOS_MODO}

        # Estado de herramientas y calibración
        self.herramienta_actual: str = "AZUL"
        self.indice_grosor: int = 1
        self.calibrado: bool = False
        self.muestras_calibracion: List[float] = []
        self.escala_palma_base: float = 0.18

        # Contadores de interacción y métricas acumuladas
        self.numero_fotograma: int = 0
        self.tiempo_inicio: float = time.time()
        self.longitud_total_px: float = 0.0
        self.total_deshacer: int = 0
        self.total_limpiar: int = 0

        # Control de dwell (mantener cursor sobre un botón) y cooldown de acciones
        self.boton_hover: Optional[str] = None
        self.frames_hover: int = 0
        self.cooldown_accion: int = 0
        self.mensaje_hud: str = ""
        self.frames_mensaje: int = 0

    def reiniciar_calibracion(self):
        """Reinicia las muestras de calibración manteniendo el lienzo actual."""
        self.calibrado = False
        self.muestras_calibracion.clear()
        self.cola_x.clear()
        self.cola_y.clear()
        self.finalizar_trazo_actual()
        self._mostrar_mensaje("Recalibrando: muestre su mano abierta", 45)

    def limpiar_lienzo(self):
        """Borra el lienzo y vacía la pila de trazos."""
        self.finalizar_trazo_actual()
        self.pila_trazos.clear()
        self.lienzo[:] = 0
        self.total_limpiar += 1
        self._mostrar_mensaje("Lienzo limpiado", 35)

    def deshacer_ultimo_trazo(self) -> bool:
        """Aplica pop() sobre la pila LIFO de trazos y redibuja el lienzo."""
        self.finalizar_trazo_actual()
        if not self.pila_trazos:
            self._mostrar_mensaje("Pila vacia: nada que deshacer", 30)
            return False

        self.pila_trazos.pop()
        self.total_deshacer += 1
        self._reconstruir_lienzo_desde_pila()
        self._mostrar_mensaje(f"Deshacer (trazos en pila: {len(self.pila_trazos)})", 35)
        return True

    def finalizar_trazo_actual(self):
        """Si hay un trazo activo con al menos 2 puntos, lo apila en pila_trazos."""
        if self.trazo_actual is not None:
            if len(self.trazo_actual["puntos"]) >= 2:
                self.pila_trazos.append(self.trazo_actual)
            self.trazo_actual = None

    def _reconstruir_lienzo_desde_pila(self):
        """Redibuja el lienzo completo recorriendo pila_trazos de base a tope."""
        self.lienzo[:] = 0
        for trazo in self.pila_trazos:
            puntos = trazo["puntos"]
            color = trazo["color_bgr"]
            grosor = trazo["grosor"]
            for i in range(1, len(puntos)):
                cv2.line(self.lienzo, puntos[i - 1], puntos[i], color, grosor, cv2.LINE_AA)

    def _mostrar_mensaje(self, texto: str, frames: int = 35):
        self.mensaje_hud = texto
        self.frames_mensaje = frames

    def _asegurar_dimensiones(self, ancho: int, alto: int):
        """Ajusta el tamaño del lienzo si la cámara cambia de resolución."""
        if ancho != self.ancho or alto != self.alto:
            self.ancho = ancho
            self.alto = alto
            self.lienzo = cv2.resize(self.lienzo, (ancho, alto), interpolation=cv2.INTER_NEAREST)

    def _obtener_zonas_barra(self) -> Dict[str, Tuple[int, int, int, int]]:
        """Calcula los rectángulos (x1, y1, x2, y2) de cada botón según la resolución."""
        alto_barra = int(self.alto * PROPORCION_BARRA_SUPERIOR)
        margen = 4
        n_botones = len(BOTONES_BARRA)
        ancho_celda = self.ancho // n_botones
        zonas = {}
        for idx, nombre in enumerate(BOTONES_BARRA):
            x1 = idx * ancho_celda + margen
            x2 = (idx + 1) * ancho_celda - margen
            y1 = margen
            y2 = alto_barra - margen
            zonas[nombre] = (x1, y1, x2, y2)
        return zonas

    def _aplicar_boton(self, nombre_boton: str):
        """Ejecuta la acción correspondiente al botón seleccionado de la barra."""
        if nombre_boton in PALETA_COLORES:
            self.herramienta_actual = nombre_boton
            etiqueta = "Borrador activo" if nombre_boton == "BORRADOR" else f"Color: {nombre_boton}"
            self._mostrar_mensaje(etiqueta, 30)
        elif nombre_boton == "GROSOR":
            self.indice_grosor = (self.indice_grosor + 1) % len(GROSORES_DISPONIBLES)
            nombre_grosor, px = GROSORES_DISPONIBLES[self.indice_grosor]
            self._mostrar_mensaje(f"Grosor: {nombre_grosor} ({px}px)", 30)
            self.cooldown_accion = FRAMES_COOLDOWN_ACCION
        elif nombre_boton == "DESHACER":
            self.deshacer_ultimo_trazo()
            self.cooldown_accion = FRAMES_COOLDOWN_ACCION
        elif nombre_boton == "LIMPIAR":
            self.limpiar_lienzo()
            self.cooldown_accion = FRAMES_COOLDOWN_ACCION

    def _grosor_actual_escalado(self, factor_distancia: float) -> int:
        """Devuelve el grosor del pincel escalado ligeramente si es borrador o pincel."""
        _, grosor_base = GROSORES_DISPONIBLES[self.indice_grosor]
        if self.herramienta_actual == "BORRADOR":
            return grosor_base * 3
        factor_acotado = max(0.7, min(1.5, factor_distancia))
        return max(2, int(round(grosor_base * factor_acotado)))

    def _dibujar_barra_herramientas(self, frame: np.ndarray, zonas: Dict[str, Tuple[int, int, int, int]]):
        """Dibuja los botones de colores y acciones en la parte superior del fotograma."""
        alto_barra = int(self.alto * PROPORCION_BARRA_SUPERIOR)
        cv2.rectangle(frame, (0, 0), (self.ancho, alto_barra), (28, 28, 32), -1)

        nombre_grosor, _ = GROSORES_DISPONIBLES[self.indice_grosor]

        for nombre, (x1, y1, x2, y2) in zonas.items():
            if nombre in PALETA_COLORES and nombre != "BORRADOR":
                color_fondo = PALETA_COLORES[nombre]
                color_texto = (20, 20, 20) if nombre in ("AMARILLO", "VERDE") else (255, 255, 255)
            elif nombre == "BORRADOR":
                color_fondo = (75, 75, 82)
                color_texto = (255, 255, 255)
            else:
                color_fondo = (55, 65, 85)
                color_texto = (255, 255, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color_fondo, -1)

            # Resaltar herramienta activa o hover
            if nombre == self.herramienta_actual:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 3)
            elif nombre == self.boton_hover:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (140, 140, 150), 1)

            etiqueta = f"{nombre_grosor.upper()}" if nombre == "GROSOR" else nombre
            if len(etiqueta) > 8:
                etiqueta = etiqueta[:8]

            escala_txt = max(0.32, min(0.48, self.ancho / 1550.0))
            tam_txt, _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, escala_txt, 1)
            tx = x1 + max(2, (x2 - x1 - tam_txt[0]) // 2)
            ty = y1 + (y2 - y1 + tam_txt[1]) // 2
            cv2.putText(
                frame,
                etiqueta,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                escala_txt,
                color_texto,
                1,
                cv2.LINE_AA,
            )

    def procesar_frame(self, frame_bgr: np.ndarray, detector: vision.HandLandmarker) -> Tuple[np.ndarray, Dict]:
        """
        Procesa un fotograma BGR:
        1. Ejecuta MediaPipe HandLandmarker.
        2. Calibra si aún está en fase inicial.
        3. Suaviza el índice con deque, clasifica gesto y dibuja o selecciona.
        4. Registra solo métricas numéricas del fotograma.
        """
        alto, ancho = frame_bgr.shape[:2]
        self._asegurar_dimensiones(ancho, alto)
        self.numero_fotograma += 1
        tiempo_relativo = round(time.time() - self.tiempo_inicio, 4)

        if self.cooldown_accion > 0:
            self.cooldown_accion -= 1
        if self.frames_mensaje > 0:
            self.frames_mensaje -= 1

        frame = frame_bgr.copy()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        resultado = detector.detect(imagen_mp)

        modo_actual = "sin_mano"
        suave_x = -1
        suave_y = -1
        tamano_palma_norm = 0.0
        factor_distancia = 1.0
        distancia_paso_px = 0.0
        dedos_levantados = 0

        zonas_barra = self._obtener_zonas_barra()
        alto_barra = int(self.alto * PROPORCION_BARRA_SUPERIOR)

        if resultado.hand_landmarks:
            mano = resultado.hand_landmarks[0]
            tamano_palma_norm = calcular_tamano_palma(mano)

            # Convertir los 21 puntos a píxeles
            pixeles = [(int(p.x * ancho), int(p.y * alto)) for p in mano]

            # Dibujar esqueleto sutil de la mano
            for a, b in CONEXIONES_MANO:
                cv2.line(frame, pixeles[a], pixeles[b], (180, 220, 180), 1, cv2.LINE_AA)
            for px, py in pixeles:
                cv2.circle(frame, (px, py), 3, (0, 180, 255), -1)

            # Suavizado con deque (cola FIFO de longitud fija)
            self.cola_x.append(pixeles[8][0])
            self.cola_y.append(pixeles[8][1])
            suave_x = int(sum(self.cola_x) / len(self.cola_x))
            suave_y = int(sum(self.cola_y) / len(self.cola_y))

            # Fase de calibración inicial
            if not self.calibrado:
                modo_actual = "calibrando"
                if MIN_TAMANO_PALMA_NORM <= tamano_palma_norm <= MAX_TAMANO_PALMA_NORM:
                    self.muestras_calibracion.append(tamano_palma_norm)

                if len(self.muestras_calibracion) >= FRAMES_CALIBRACION:
                    self.escala_palma_base = float(np.median(self.muestras_calibracion))
                    self.calibrado = True
                    self._mostrar_mensaje("Calibracion lista! Ya puedes pintar", 45)
            else:
                factor_distancia = tamano_palma_norm / max(self.escala_palma_base, MIN_TAMANO_PALMA_NORM)
                estados_dedos = detectar_dedos_levantados(mano, tamano_palma_norm)
                dedos_levantados = sum(estados_dedos)
                modo_actual = clasificar_modo_pintor(estados_dedos, self.herramienta_actual)

                palma_px = max(20.0, tamano_palma_norm * min(ancho, alto))
                dist_min_px = palma_px * FACTOR_MIN_MOVIMIENTO
                dist_salto_px = palma_px * FACTOR_SALTO_TRAZO
                radio_cursor = int(max(RADIO_PUNTERO_MIN, min(RADIO_PUNTERO_MAX, palma_px * FACTOR_RADIO_PUNTERO)))

                if modo_actual in ("dibujar", "borrador") and suave_y > alto_barra:
                    self.boton_hover = None
                    self.frames_hover = 0
                    color_trazo = PALETA_COLORES[self.herramienta_actual]
                    grosor_trazo = self._grosor_actual_escalado(factor_distancia)

                    if self.trazo_actual is None:
                        self.trazo_actual = {
                            "color_bgr": color_trazo,
                            "grosor": grosor_trazo,
                            "puntos": [(suave_x, suave_y)],
                        }
                    else:
                        ux, uy = self.trazo_actual["puntos"][-1]
                        distancia = math.hypot(suave_x - ux, suave_y - uy)
                        if distancia > dist_salto_px:
                            # Evita líneas rectas largas si la mano reaparece en otro lado
                            self.finalizar_trazo_actual()
                            self.trazo_actual = {
                                "color_bgr": color_trazo,
                                "grosor": grosor_trazo,
                                "puntos": [(suave_x, suave_y)],
                            }
                        elif distancia >= dist_min_px:
                            cv2.line(self.lienzo, (ux, uy), (suave_x, suave_y), color_trazo, grosor_trazo, cv2.LINE_AA)
                            self.trazo_actual["puntos"].append((suave_x, suave_y))
                            distancia_paso_px = distancia
                            if modo_actual == "dibujar":
                                self.longitud_total_px += distancia

                    # Cursor en pantalla
                    color_cursor = (255, 255, 255) if modo_actual == "borrador" else color_trazo
                    cv2.circle(frame, (suave_x, suave_y), radio_cursor, color_cursor, 2)
                    cv2.circle(frame, (suave_x, suave_y), 3, color_cursor, -1)

                elif modo_actual == "seleccion":
                    self.finalizar_trazo_actual()
                    cv2.circle(frame, (suave_x, suave_y), radio_cursor + 2, (0, 255, 255), 2)

                    # Verificar si el puntero está sobre algún botón superior
                    boton_actual = None
                    for nombre, (bx1, by1, bx2, by2) in zonas_barra.items():
                        if bx1 <= suave_x <= bx2 and by1 <= suave_y <= by2:
                            boton_actual = nombre
                            break

                    if boton_actual is not None and self.cooldown_accion == 0:
                        if boton_actual == self.boton_hover:
                            self.frames_hover += 1
                        else:
                            self.boton_hover = boton_actual
                            self.frames_hover = 1

                        if self.frames_hover >= FRAMES_CONFIRMACION_BOTON:
                            self._aplicar_boton(boton_actual)
                            self.frames_hover = 0
                    else:
                        self.boton_hover = None
                        self.frames_hover = 0
                else:
                    # Modo pausa o cursor dentro de barra en modo dibujar
                    self.finalizar_trazo_actual()
                    self.boton_hover = None
                    self.frames_hover = 0
                    cv2.circle(frame, (suave_x, suave_y), radio_cursor, (180, 180, 180), 2)
        else:
            self.finalizar_trazo_actual()
            self.cola_x.clear()
            self.cola_y.clear()
            self.boton_hover = None
            self.frames_hover = 0

        # Superponer los trazos dibujados del lienzo sobre el fotograma de cámara
        mascara_trazos = np.any(self.lienzo > 0, axis=2)
        frame[mascara_trazos] = self.lienzo[mascara_trazos]

        # Dibujar la barra de herramientas superior
        self._dibujar_barra_herramientas(frame, zonas_barra)

        # Panel inferior de estado y calibración
        self._dibujar_panel_estado(frame, modo_actual, factor_distancia)

        # Registrar métricas estrictamente numéricas del fotograma
        self.conteo_modos[modo_actual] = self.conteo_modos.get(modo_actual, 0) + 1
        self.metricas_sesion.append({
            "fotograma": int(self.numero_fotograma),
            "tiempo_seg": float(tiempo_relativo),
            "mano_detectada": 1 if resultado.hand_landmarks else 0,
            "calibrado": 1 if self.calibrado else 0,
            "modo_id": int(CODIGOS_MODO[modo_actual]),
            "color_id": int(CODIGOS_COLOR[self.herramienta_actual]),
            "grosor_px": int(GROSORES_DISPONIBLES[self.indice_grosor][1]),
            "dedos_levantados": int(dedos_levantados),
            "indice_x": int(suave_x),
            "indice_y": int(suave_y),
            "tamano_palma_norm": round(tamano_palma_norm, 5),
            "factor_distancia": round(factor_distancia, 4),
            "distancia_paso_px": round(distancia_paso_px, 2),
            "trazos_en_pila": int(len(self.pila_trazos)),
        })

        info = {
            "fotograma": self.numero_fotograma,
            "calibrado": self.calibrado,
            "progreso_calibracion": f"{len(self.muestras_calibracion)}/{FRAMES_CALIBRACION}",
            "modo": modo_actual,
            "herramienta": self.herramienta_actual,
            "grosor": GROSORES_DISPONIBLES[self.indice_grosor][0],
            "trazos_en_pila": len(self.pila_trazos),
            "longitud_total_px": round(self.longitud_total_px, 1),
            "factor_distancia": round(factor_distancia, 2),
        }
        return frame, info

    def _dibujar_panel_estado(self, frame: np.ndarray, modo_actual: str, factor_distancia: float):
        """Dibuja la barra inferior con el estado actual o progreso de calibración."""
        cv2.rectangle(frame, (0, self.alto - 34), (self.ancho, self.alto), (20, 20, 24), -1)

        if not self.calibrado:
            progreso = len(self.muestras_calibracion)
            texto = f"CALIBRANDO ({progreso}/{FRAMES_CALIBRACION}): Muestre mano abierta"
            color_txt = (0, 220, 255)
            # Barra de progreso visual
            ancho_prog = int((self.ancho - 20) * (progreso / FRAMES_CALIBRACION))
            cv2.rectangle(frame, (10, self.alto - 42), (self.ancho - 10, self.alto - 36), (70, 70, 70), -1)
            cv2.rectangle(frame, (10, self.alto - 42), (10 + ancho_prog, self.alto - 36), (0, 220, 255), -1)
        elif self.frames_mensaje > 0 and self.mensaje_hud:
            texto = self.mensaje_hud
            color_txt = (120, 255, 140)
        else:
            desc = DESCRIPCION_MODOS.get(modo_actual, modo_actual)
            texto = f"{desc} | Trazos: {len(self.pila_trazos)} | Escala: {factor_distancia:.2f}x"
            color_txt = (230, 230, 235)

        cv2.putText(
            frame,
            texto,
            (12, self.alto - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color_txt,
            1,
            cv2.LINE_AA,
        )

    def construir_dataframe_y_resumen(self) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Convierte las métricas numéricas a DataFrame de pandas y calcula un resumen
        estrictamente numérico (nunca guarda imágenes ni video).
        """
        self.finalizar_trazo_actual()
        df = pd.DataFrame(self.metricas_sesion)

        if df.empty:
            resumen = {
                "total_fotogramas": 0,
                "fotogramas_con_mano": 0,
                "fotogramas_dibujando": 0,
                "trazos_finales_en_pila": 0,
                "longitud_total_px": 0.0,
                "escala_palma_base": 0.0,
                "total_deshacer": 0,
                "total_limpiar": 0,
            }
            return df, resumen

        resumen = {
            "total_fotogramas": int(len(df)),
            "fotogramas_con_mano": int(df["mano_detectada"].sum()),
            "fotogramas_dibujando": int((df["modo_id"] == CODIGOS_MODO["dibujar"]).sum()),
            "fotogramas_seleccion": int((df["modo_id"] == CODIGOS_MODO["seleccion"]).sum()),
            "trazos_finales_en_pila": int(len(self.pila_trazos)),
            "longitud_total_px": round(float(self.longitud_total_px), 2),
            "escala_palma_base": round(float(self.escala_palma_base), 5),
            "factor_distancia_promedio": round(
                float(df.loc[df["mano_detectada"] == 1, "factor_distancia"].mean() or 1.0), 4
            ),
            "total_deshacer": int(self.total_deshacer),
            "total_limpiar": int(self.total_limpiar),
            "duracion_seg": round(float(df["tiempo_seg"].max()), 2),
        }
        return df, resumen

    def exportar_metricas_json(self, ruta_json: str = ARCHIVO_JSON_POR_DEFECTO) -> Tuple[pd.DataFrame, Dict[str, float], str]:
        """Guarda únicamente el resumen numérico y los registros numéricos en un JSON."""
        df, resumen = self.construir_dataframe_y_resumen()
        payload = {
            "resumen_numerico": resumen,
            "fotogramas": df.to_dict(orient="records") if not df.empty else [],
        }
        with open(ruta_json, "w", encoding="utf-8") as archivo:
            json.dump(payload, archivo, ensure_ascii=False, indent=2)
        return df, resumen, ruta_json


# ==============================================================================
# SECCIÓN 4: EJECUCIÓN LOCAL CON CÁMARA OPENCV
# ==============================================================================

def main():
    """Prueba local en vivo usando la cámara web del computador."""
    pintor = PintorConLaMano(ancho=ANCHO_DEFECTO, alto=ALTO_DEFECTO)
    cap = cv2.VideoCapture(INDICE_CAMARA)

    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir la cámara {INDICE_CAMARA}.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO_DEFECTO)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO_DEFECTO)

    print("=" * 64)
    print(" PINTOR CON LA MANO - MEDIAPIPE HANDS (UTS)")
    print(" Controles gestuales:")
    print("   - Inicio: mano abierta para calibración automática")
    print("   - Solo índice arriba: dibujar (o borrar si Borrador está activo)")
    print("   - Índice + corazón arriba: mover y seleccionar botones arriba")
    print("   - Puño / otros dedos: pausar trazo")
    print(" Teclado local: [z] Deshacer | [c] Limpiar | [r] Recalibrar | [q/ESC] Salir")
    print("=" * 64)

    with crear_detector_manos() as detector:
        while True:
            ret, fotograma = cap.read()
            if not ret:
                print("[AVISO] No se pudo capturar fotograma de la cámara.")
                break

            if VOLTEAR_HORIZONTAL:
                fotograma = cv2.flip(fotograma, 1)

            salida, _ = pintor.procesar_frame(fotograma, detector)
            cv2.imshow("Pintor con la Mano - MediaPipe (UTS)", salida)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (27, ord("q")):
                break
            elif tecla == ord("z"):
                pintor.deshacer_ultimo_trazo()
            elif tecla == ord("c"):
                pintor.limpiar_lienzo()
            elif tecla == ord("r"):
                pintor.reiniciar_calibracion()

    cap.release()
    cv2.destroyAllWindows()

    dir_actual = os.path.dirname(os.path.abspath(__file__))
    ruta_json = os.path.join(dir_actual, ARCHIVO_JSON_POR_DEFECTO)
    df, resumen, ruta_guardada = pintor.exportar_metricas_json(ruta_json)

    print("\n--- RESUMEN NUMÉRICO DE LA SESIÓN ---")
    for clave, valor in resumen.items():
        print(f"  {clave}: {valor}")

    if not df.empty:
        print("\n--- PRIMERAS 5 FILAS DEL DATAFRAME ---")
        print(df.head(5).to_string(index=False))

    print(f"\n[OK] Métricas numéricas exportadas en: {ruta_guardada}")


if __name__ == "__main__":
    main()
