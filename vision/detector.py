"""Detector CNN para el proyecto de aprendizaje por refuerzo del robot Delta.

Conserva la arquitectura, clases, regiones de interes y preprocesamiento
utilizados por el proyecto original de Redes Neuronales y Aprendizaje Profundo.

Ubicacion esperada:
    vision/detector.py
    vision/modelo_cnn/mejor_cnn_peones.pth

Prueba independiente de camara:
    python vision\\detector.py

Este modulo no abre la camara ni ejecuta acciones al importarse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


# ============================================================
# 1. CONFIGURACION
# ============================================================

VISION_DIR = Path(__file__).resolve().parent
MODEL_PATH = VISION_DIR / "modelo_cnn" / "mejor_cnn_peones.pth"

CAMERA_INDEX = 0
WINDOW_NAME = "Proyecto IA - Detector CNN de Peones"
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 540

REFERENCE_WIDTH = 1280
REFERENCE_HEIGHT = 720

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EXPECTED_CLASS_TO_IDX = {
    "ROJO": 0,
    "BLANCO": 1,
    "VACIO": 2,
}

# Coordenadas validadas en el proyecto anterior: (x, y, ancho, alto).
ROIS = {
    "P1": (44, 246, 246, 436),
    "P2": (368, 260, 234, 422),
    "P3": (677, 246, 249, 427),
    "P4": (998, 245, 225, 427),
}

try:
    RESAMPLE = Image.Resampling.BILINEAR
except AttributeError:  # Compatibilidad con versiones antiguas de Pillow.
    RESAMPLE = Image.BILINEAR


# ============================================================
# 2. ARQUITECTURA ORIGINAL DE LA CNN
# ============================================================

class CNNPeones(nn.Module):
    """Arquitectura que corresponde a los pesos de mejor_cnn_peones.pth."""

    def __init__(self) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(in_features=64, out_features=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        return self.classifier(x)


# ============================================================
# 3. CARGA Y VALIDACION DEL MODELO
# ============================================================

def load_model():
    """Carga el checkpoint y devuelve modelo, clases y dimensiones de entrada."""

    print("\n========================================")
    print("       CARGANDO MODELO CNN")
    print("========================================")
    print("Ruta del modelo:", MODEL_PATH)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "No se encontro el modelo entrenado. Se esperaba en:\n"
            f"{MODEL_PATH}\n"
            "Comprueba que mejor_cnn_peones.pth este dentro de vision\\modelo_cnn."
        )

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True,
        )
    except TypeError:
        # Compatibilidad con versiones de PyTorch que no admitan weights_only.
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            "El checkpoint no contiene la clave 'model_state_dict'."
        )

    class_to_idx = checkpoint.get("class_to_idx", EXPECTED_CLASS_TO_IDX)
    if class_to_idx != EXPECTED_CLASS_TO_IDX:
        raise ValueError(
            "El orden/codificacion de clases del checkpoint no coincide.\n"
            f"Esperado: {EXPECTED_CLASS_TO_IDX}\n"
            f"Encontrado: {class_to_idx}"
        )

    input_width = int(checkpoint.get("input_width", 128))
    input_height = int(checkpoint.get("input_height", 224))
    if input_width <= 0 or input_height <= 0:
        raise ValueError(
            f"Dimensiones de entrada invalidas: {input_width}x{input_height}."
        )

    model = CNNPeones().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    idx_to_class = {index: name for name, index in class_to_idx.items()}

    print("Modelo cargado correctamente.")
    print("Dispositivo:", DEVICE)
    print("Entrada:", f"{input_width} x {input_height}")
    print("Clases:", idx_to_class)

    return model, idx_to_class, input_width, input_height


# ============================================================
# 4. REGIONES DE INTERES (ROI)
# ============================================================

def calculate_rois(
    frame_width: int,
    frame_height: int,
) -> Dict[str, Tuple[int, int, int, int]]:
    """Escala los ROI y valida proporcion y limites del fotograma."""

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("La resolucion recibida de la camara no es valida.")

    reference_ratio = REFERENCE_WIDTH / REFERENCE_HEIGHT
    actual_ratio = frame_width / frame_height

    if abs(actual_ratio - reference_ratio) / reference_ratio > 0.01:
        raise ValueError(
            "La proporcion de la camara no coincide con la referencia.\n"
            f"Resolucion actual: {frame_width}x{frame_height}\n"
            f"Resolucion esperada: {REFERENCE_WIDTH}x{REFERENCE_HEIGHT}.\n"
            "Ajusta la camara a una proporcion 16:9 (por ejemplo, 1280x720)."
        )

    scale_x = frame_width / REFERENCE_WIDTH
    scale_y = frame_height / REFERENCE_HEIGHT
    scaled_rois = {}

    for position, (x, y, width, height) in ROIS.items():
        x1 = int(round(x * scale_x))
        y1 = int(round(y * scale_y))
        x2 = int(round((x + width) * scale_x))
        y2 = int(round((y + height) * scale_y))

        if (
            x1 < 0 or y1 < 0
            or x2 > frame_width or y2 > frame_height
            or x2 <= x1 or y2 <= y1
        ):
            raise ValueError(f"ROI invalido para {position}: {(x1, y1, x2, y2)}")

        scaled_rois[position] = (x1, y1, x2, y2)

    return scaled_rois


# ============================================================
# 5. PREPROCESAMIENTO E INFERENCIA
# ============================================================

def preprocess_crop(
    crop_bgr: np.ndarray,
    input_width: int,
    input_height: int,
) -> torch.Tensor:
    """Aplica exactamente la transformacion usada durante el entrenamiento."""

    if crop_bgr is None or crop_bgr.size == 0:
        raise ValueError("Se recibio un recorte vacio.")

    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(crop_rgb)
    image = image.resize((input_width, input_height), RESAMPLE)

    image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_array = np.transpose(image_array, (2, 0, 1)).copy()
    return torch.from_numpy(image_array)


@torch.no_grad()
def predict_positions(
    model: CNNPeones,
    frame: np.ndarray,
    scaled_rois: Dict[str, Tuple[int, int, int, int]],
    idx_to_class: Dict[int, str],
    input_width: int,
    input_height: int,
) -> dict:
    """Clasifica P1-P4 y devuelve clase y confianza de cada posicion."""

    expected_positions = ("P1", "P2", "P3", "P4")
    if any(position not in scaled_rois for position in expected_positions):
        raise ValueError("Los ROI deben contener P1, P2, P3 y P4.")

    tensors = []
    for position in expected_positions:
        x1, y1, x2, y2 = scaled_rois[position]
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            raise ValueError(f"Recorte vacio en {position}.")
        tensors.append(preprocess_crop(crop, input_width, input_height))

    batch = torch.stack(tensors, dim=0).to(DEVICE)
    outputs = model(batch)
    probabilities = torch.softmax(outputs, dim=1)
    confidences, predictions = torch.max(probabilities, dim=1)

    results = {}
    for index, position in enumerate(expected_positions):
        predicted_index = int(predictions[index].item())
        if predicted_index not in idx_to_class:
            raise ValueError(f"Indice de clase no reconocido: {predicted_index}.")

        results[position] = {
            "class": idx_to_class[predicted_index],
            "confidence": float(confidences[index].item()),
        }

    return results


# ============================================================
# 6. VISUALIZACION
# ============================================================

def get_class_color(class_name: str) -> Tuple[int, int, int]:
    """Devuelve colores BGR para dibujar las clases en OpenCV."""
    if class_name == "ROJO":
        return (0, 0, 255)
    if class_name == "BLANCO":
        return (255, 255, 255)
    return (180, 180, 180)


def draw_results(frame: np.ndarray, scaled_rois: dict, results: dict):
    """Dibuja los cuatro ROI, las predicciones y el resumen."""

    display = frame.copy()
    counts = {"ROJO": 0, "BLANCO": 0, "VACIO": 0}

    for position in ("P1", "P2", "P3", "P4"):
        result = results[position]
        class_name = result["class"]
        confidence = float(result["confidence"])
        counts[class_name] += 1

        x1, y1, x2, y2 = scaled_rois[position]
        color = get_class_color(class_name)
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 3)

        label = f"{position}: {class_name} {confidence * 100:.1f}%"
        text_y = max(y1 - 10, 25)
        cv2.rectangle(
            display,
            (x1, text_y - 23),
            (min(x1 + 250, display.shape[1] - 1), text_y + 5),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            display,
            label,
            (x1 + 5, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )

    total_peones = counts["ROJO"] + counts["BLANCO"]
    summary = (
        f"ROJOS: {counts['ROJO']} | BLANCOS: {counts['BLANCO']} | "
        f"VACIOS: {counts['VACIO']} | TOTAL: {total_peones}/4"
    )
    cv2.rectangle(display, (0, 0), (display.shape[1], 48), (20, 20, 20), -1)
    cv2.putText(
        display,
        summary,
        (15, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return display, counts


# ============================================================
# 7. PRUEBA INDEPENDIENTE CON LA LOGITECH
# ============================================================

def main() -> int:
    """Abre la camara y muestra las predicciones. No controla el robot."""

    print("\n==============================================")
    print(" PRUEBA DEL DETECTOR CNN - PROYECTO DE IA")
    print("==============================================")
    print("Arduino: NO se conecta")
    print("Bluetooth: NO se abre")
    print("Movimiento del robot: NO")

    try:
        model, idx_to_class, input_width, input_height = load_model()
    except Exception as error:
        print(f"\nERROR al cargar el modelo: {error}")
        return 1

    print("\nAbriendo camara Logitech...")
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        camera.release()
        print(
            "ERROR: no se pudo abrir la camara. Comprueba CAMERA_INDEX "
            "y que la Logitech no este ocupada por otra aplicacion."
        )
        return 1

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, REFERENCE_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, REFERENCE_HEIGHT)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    scaled_rois = None
    print("Camara abierta. Presiona Q o ESC para salir.")
    print("Esta prueba solamente reconoce piezas; no mueve el robot.")

    try:
        while True:
            success, frame = camera.read()
            if not success or frame is None:
                print("ERROR: no se pudo obtener imagen de la camara.")
                return 1

            frame_height, frame_width = frame.shape[:2]
            if scaled_rois is None:
                scaled_rois = calculate_rois(frame_width, frame_height)
                print(f"Resolucion real: {frame_width}x{frame_height}")
                print("ROI P1, P2, P3 y P4 configurados.")

            results = predict_positions(
                model,
                frame,
                scaled_rois,
                idx_to_class,
                input_width,
                input_height,
            )
            display, _ = draw_results(frame, scaled_rois, results)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("\nSolicitud de salida recibida.")
                break

    except Exception as error:
        print(f"\nERROR durante la prueba de camara: {error}")
        return 1
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Camara liberada. Prueba finalizada sin mover el robot.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
