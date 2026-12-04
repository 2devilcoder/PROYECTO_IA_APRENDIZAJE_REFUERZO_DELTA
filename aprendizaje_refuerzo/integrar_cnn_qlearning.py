"""Integra la CNN de cuatro posiciones con la política Q-Learning guardada.

Este programa NO se comunica con Arduino, Bluetooth ni servomotores.
Por defecto abre la cámara y muestra la acción recomendada, sin ejecutarla.

Desde la carpeta principal del proyecto:
    python aprendizaje_refuerzo\\integrar_cnn_qlearning.py --verificar
    python aprendizaje_refuerzo\\integrar_cnn_qlearning.py
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# La raíz del proyecto se añade para que el import funcione al ejecutar este
# archivo desde aprendizaje_refuerzo\\ en Windows.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision.detector import (  # noqa: E402
    calculate_rois,
    draw_results,
    load_model,
    predict_positions,
)

from robot.comunicacion_robot import (
    cargar_transferencia,
    leer_trayectoria,
    obtener_ruta_transferencia,
    validar_todas_las_trayectorias,
)


Q_TABLE_PATH = PROJECT_ROOT / "resultados" / "q_table_delta.npz"
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
# Configuración de visualización (no modifica la captura de la CNN).
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 540
WINDOW_NAME = "Integracion CNN + Q-Learning (sin movimiento)"
CONFIDENCE_THRESHOLD = 0.80
POSITIONS = ("P1", "P2", "P3", "P4")
VALID_CLASSES = {"ROJO", "BLANCO", "VACIO"}
EXPECTED_TARGET = ("BLANCO", "ROJO", "BLANCO", "VACIO")


@dataclass
class QPolicy:
    q_table: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    target_state: Tuple[str, str, str, str]
    alpha: float
    gamma: float
    state_to_index: Dict[Tuple[str, str, str, str], int]


def load_q_policy(path: Path = Q_TABLE_PATH) -> QPolicy:
    """Carga y valida la Q-table sin modificar el archivo."""
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró la tabla Q: {path}")

    with np.load(path, allow_pickle=False) as data:
        required = {"q_table", "states", "actions", "target_state", "alpha", "gamma"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(
                "La Q-table no contiene las claves requeridas: "
                + ", ".join(sorted(missing))
            )

        q_table = np.asarray(data["q_table"], dtype=np.float64).copy()
        states = np.asarray(data["states"]).astype(str)
        actions = np.asarray(data["actions"], dtype=np.int64)
        target_array = np.asarray(data["target_state"]).astype(str)
        alpha = float(np.asarray(data["alpha"]).item())
        gamma = float(np.asarray(data["gamma"]).item())

    if states.ndim != 2 or states.shape[1] != 4:
        raise ValueError(f"Formato de estados inesperado: {states.shape}; se esperaba (N, 4).")
    if actions.ndim != 2 or actions.shape[1] != 2:
        raise ValueError(f"Formato de acciones inesperado: {actions.shape}; se esperaba (M, 2).")
    if q_table.shape != (states.shape[0], actions.shape[0]):
        raise ValueError(
            f"Dimensiones incompatibles: Q={q_table.shape}, "
            f"estados={states.shape}, acciones={actions.shape}."
        )
    if target_array.shape != (4,):
        raise ValueError(f"Formato de target_state inesperado: {target_array.shape}.")
    if not np.isfinite(q_table).all():
        raise ValueError("La tabla Q contiene valores NaN o infinitos.")
    if np.any(actions < 0) or np.any(actions >= 4):
        raise ValueError("Hay índices de posición fuera del rango 0..3 en las acciones.")
    if np.any(actions[:, 0] == actions[:, 1]):
        raise ValueError("La tabla de acciones contiene movimientos de una posición hacia sí misma.")

    state_tuples = [tuple(row.tolist()) for row in states]
    if len(set(state_tuples)) != len(state_tuples):
        raise ValueError("La tabla de estados contiene configuraciones duplicadas.")

    target = tuple(target_array.tolist())
    if target != EXPECTED_TARGET:
        raise ValueError(
            "El objetivo guardado no coincide con el objetivo definido para este proyecto.\n"
            f"Esperado: {EXPECTED_TARGET}\nEncontrado: {target}"
        )

    state_to_index = {state: index for index, state in enumerate(state_tuples)}

    # Se comprueba que cada estado guardado conserva el inventario esperado.
    expected_inventory = Counter({"BLANCO": 2, "ROJO": 1, "VACIO": 1})
    for index, state in enumerate(state_tuples):
        if Counter(state) != expected_inventory:
            raise ValueError(
                f"El estado {index} no conserva el inventario esperado: {state}."
            )

    return QPolicy(
        q_table=q_table,
        states=states,
        actions=actions,
        target_state=target,  # type: ignore[arg-type]
        alpha=alpha,
        gamma=gamma,
        state_to_index=state_to_index,
    )


def state_from_predictions(results: dict) -> Tuple[str, str, str, str]:
    """Extrae el estado P1-P4 del formato devuelto por predict_positions()."""
    missing = [position for position in POSITIONS if position not in results]
    if missing:
        raise ValueError("Faltan predicciones para: " + ", ".join(missing))

    state: List[str] = []
    for position in POSITIONS:
        class_name = str(results[position]["class"]).upper()
        if class_name not in VALID_CLASSES:
            raise ValueError(f"Clase no reconocida en {position}: {class_name}")
        state.append(class_name)
    return tuple(state)  # type: ignore[return-value]


def validate_observation(results: dict, threshold: float = CONFIDENCE_THRESHOLD) -> Tuple[bool, str]:
    """Impide recomendar acciones con baja confianza o inventario incorrecto."""
    low_confidence = []
    for position in POSITIONS:
        confidence = float(results[position]["confidence"])
        if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            return False, f"Confianza inválida en {position}: {confidence}"
        if confidence < threshold:
            low_confidence.append(f"{position}={confidence * 100:.1f}%")

    if low_confidence:
        return (
            False,
            f"Confianza inferior al umbral de {threshold * 100:.0f}%: "
            + ", ".join(low_confidence),
        )

    state = state_from_predictions(results)
    inventory = Counter(state)
    expected_inventory = Counter({"BLANCO": 2, "ROJO": 1, "VACIO": 1})
    if inventory != expected_inventory:
        return (
            False,
            "Inventario no válido. Se requieren 2 BLANCO, 1 ROJO y 1 VACIO; "
            f"se observó {dict(inventory)}",
        )

    return True, "Observación válida"


def recommend_action(
    state: Tuple[str, str, str, str], policy: QPolicy
) -> dict:
    """Selecciona la acción legal de mayor Q para el estado observado."""
    if state == policy.target_state:
        return {"status": "target", "message": "OBJETIVO ALCANZADO. No se requiere movimiento."}

    state_index = policy.state_to_index.get(state)
    if state_index is None:
        return {
            "status": "unknown_state",
            "message": "La configuración no está incluida entre los estados aprendidos.",
        }

    empty_positions = [i for i, value in enumerate(state) if value == "VACIO"]
    if len(empty_positions) != 1:
        return {"status": "invalid_state", "message": "El estado debe contener exactamente un VACIO."}
    empty_index = empty_positions[0]

    valid_action_indices = [
        action_index
        for action_index, (origin, destination) in enumerate(policy.actions)
        if int(destination) == empty_index
        and int(origin) != empty_index
        and state[int(origin)] != "VACIO"
    ]
    if not valid_action_indices:
        return {"status": "no_action", "message": "No se encontraron acciones legales para este estado."}

    values = policy.q_table[state_index, valid_action_indices]
    max_q = float(np.max(values))
    best_action_indices = [
        valid_action_indices[i]
        for i, value in enumerate(values)
        if np.isclose(float(value), max_q, rtol=1e-9, atol=1e-9)
    ]

    # En caso de empate se conserva el primer índice del orden almacenado.
    selected_index = best_action_indices[0]
    origin, destination = (int(v) for v in policy.actions[selected_index])
    return {
        "status": "action",
        "origin": origin,
        "destination": destination,
        "q_value": max_q,
        "action_index": selected_index,
        "tie_count": len(best_action_indices),
        "valid_action_indices": valid_action_indices,
    }


def format_state(state: Tuple[str, str, str, str]) -> str:
    return " | ".join(f"{position}={value}" for position, value in zip(POSITIONS, state))

@lru_cache(maxsize=12)
def obtener_informacion_transferencia(
    origen: str,
    destino: str
) -> Tuple[str, int]:
    """
    Obtiene el nombre y la cantidad de puntos del TXT
    correspondiente a una accion del agente.
    """

    ruta = obtener_ruta_transferencia(origen, destino)

    puntos = leer_trayectoria(ruta)

    return ruta.name, len(puntos)

def format_action(decision: dict) -> str:
    """
    Convierte la decision Q-Learning en una recomendacion
    e identifica el archivo TXT correspondiente.
    """

    if decision["status"] == "action":

        origin = POSITIONS[decision["origin"]]
        destination = POSITIONS[decision["destination"]]

        try:
            nombre_archivo, cantidad_puntos = (
                obtener_informacion_transferencia(
                    origin,
                    destination
                )
            )

        except Exception as error:
            return (
                f"TRANSFERENCIA NO DISPONIBLE: "
                f"{origin} -> {destination} | {error}"
            )

        tie_note = (
            " (empate)"
            if decision["tie_count"] > 1
            else ""
        )

        return (
            f"MOVER({origin} -> {destination})"
            f" | Q={decision['q_value']:.4f}"
            f"{tie_note}"
            f" | TXT={nombre_archivo}"
            f" | PUNTOS={cantidad_puntos}"
        )

    return str(
        decision.get(
            "message",
            "Sin recomendacion"
        )
    )


def verify_without_camera(policy: QPolicy) -> int:
    """Comprueba la carga de la CNN y la política Q sin abrir la cámara."""
    print("\nVERIFICACIÓN LÓGICA: CNN + TABLA Q")
    print("Se cargarán los pesos de la CNN, pero no se abrirá la cámara.")
    print("No se conecta ningún dispositivo.")
    _model, idx_to_class, input_width, input_height = load_model()
    if set(idx_to_class.values()) != VALID_CLASSES:
        raise ValueError(
            "Las clases de la CNN no coinciden con las esperadas: "
            f"{sorted(VALID_CLASSES)}. Encontradas: {sorted(idx_to_class.values())}"
        )
    print(
        f"CNN validada: entrada {input_width}x{input_height}; "
        f"clases {idx_to_class}"
    )
    del _model
    print("Objetivo:", format_state(policy.target_state))
    print("\nPOLÍTICA PARA LOS ESTADOS GUARDADOS")

    failures = 0
    for index, row in enumerate(policy.states):
        state = tuple(row.tolist())
        decision = recommend_action(state, policy)  # type: ignore[arg-type]
        print(f"\nEstado {index + 1:02d}: {format_state(state)}")
        if decision["status"] == "action":
            valid_actions = decision["valid_action_indices"]
            print("Acciones legales:", len(valid_actions))
            print("Recomendación:", format_action(decision))
        elif decision["status"] == "target":
            print("Recomendación: ninguna; el objetivo ya está cumplido.")
        else:
            print("ERROR:", decision.get("message", decision["status"]))
            failures += 1

    print("\nRESUMEN")
    print(f"Estados comprobados: {len(policy.states)}")
    print(f"Estados con recomendación válida o ya en objetivo: {len(policy.states) - failures}")
    print(f"Errores: {failures}")
    if failures == 0:
        print("RESULTADO: verificación lógica correcta.")
    else:
        print("RESULTADO: hay errores; no continúes con la cámara.")
    return 0 if failures == 0 else 1


def run_camera(policy: QPolicy) -> int:
    """Muestra la predicción y la acción sugerida; nunca ejecuta movimientos."""
    print("\nCARGANDO CNN Y PREPARANDO LA CÁMARA")
    model, idx_to_class, input_width, input_height = load_model()

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"No se pudo abrir la cámara con índice {CAMERA_INDEX}. "
            "Comprueba que la Logitech esté conectada y que ninguna otra aplicación la use."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    try:
        ok, first_frame = camera.read()
        if not ok or first_frame is None:
            raise RuntimeError("La cámara se abrió, pero no entregó un fotograma válido.")

        frame_height, frame_width = first_frame.shape[:2]
        scaled_rois = calculate_rois(frame_width, frame_height)
        print(f"Cámara abierta: {frame_width}x{frame_height}")
        print("Regiones P1-P4 calculadas correctamente.")
        print(f"Umbral mínimo de confianza: {CONFIDENCE_THRESHOLD * 100:.0f}%")
        print("MODO SEGURO: solo recomendaciones; no hay conexión con el robot.")
        print("Presiona Q en la ventana de video para salir.")
        # Crear una ventana redimensionable y ajustarla al monitor.
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)

        last_log_key: Optional[Tuple[object, ...]] = None
        frame = first_frame

        while True:
            results = predict_positions(
                model=model,
                frame=frame,
                scaled_rois=scaled_rois,
                idx_to_class=idx_to_class,
                input_width=input_width,
                input_height=input_height,
            )
            display, _counts = draw_results(frame, scaled_rois, results)
            valid, validation_message = validate_observation(results)

            if valid:
                state = state_from_predictions(results)
                decision = recommend_action(state, policy)
                recommendation = format_action(decision)
                log_key: Tuple[object, ...] = (state, decision.get("status"), decision.get("origin"), decision.get("destination"))
            else:
                state = None
                decision = {"status": "blocked", "message": validation_message}
                recommendation = "SIN RECOMENDACIÓN: " + validation_message
                log_key = ("blocked", validation_message)

            # Banda inferior con la decisión actual.
            band_height = 78
            cv2.rectangle(
                display,
                (0, display.shape[0] - band_height),
                (display.shape[1], display.shape[0]),
                (20, 20, 20),
                -1,
            )
            cv2.putText(
                display,
                recommendation[:115],
                (15, display.shape[0] - 43),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "SOLO SIMULACION DE DECISION - ROBOT NO CONECTADO - Q: SALIR",
                (15, display.shape[0] - 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            if log_key != last_log_key:
                print("\nOBSERVACIÓN DE LA CNN")
                for position in POSITIONS:
                    result = results[position]
                    print(
                        f"{position}: {result['class']} "
                        f"({float(result['confidence']) * 100:.2f}%)"
                    )
                if state is not None:
                    print("Estado:", format_state(state))
                else:
                    print("Decisión bloqueada:", validation_message)
                print("Recomendación:", recommendation)
                last_log_key = log_key

            #cv2.imshow("Integracion CNN + Q-Learning (sin movimiento)", display)
            #key = cv2.waitKey(1) & 0xFF
            #if key == ord("q"):
            #    break
            # Redimensionar únicamente la imagen de visualización.
            # La CNN continúa trabajando con el fotograma original de 1280x720.
            display_resized = cv2.resize(
                display,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                interpolation=cv2.INTER_AREA,
           )

            cv2.imshow(WINDOW_NAME, display_resized)


            key = cv2.waitKey(1) & 0xFF

            # Salir de la aplicacion.
            if key == ord("q"):
                if key == ord("q"):
                    print("\nSe presionó Q. Saliendo de la aplicación.")
                break

            # Cargar la trayectoria seleccionada.
            if key == ord("c"):
                print("\n==============================================")
                print(" SOLICITUD DE CARGA DE TRAYECTORIA")
                print("==============================================")

                # No permitir cargas si la observacion no es valida.

                if not valid:
                    print("CARGA BLOQUEADA.")
                    print("La observacion de la CNN no es valida.")

                # Tampoco cargar si se alcanzo el objetivo.
                elif decision.get("status") != "action":
                    print("No hay ninguna transferencia pendiente.")
                    print(decision.get("message", ""))
                
                else:
                    origen = POSITIONS[decision["origin"]]
                    destino = POSITIONS[decision["destination"]]

                    nombre_archivo, cantidad_puntos = (
                        obtener_informacion_transferencia(
                            origen,
                            destino 
                        )
                    )

                    print("Estado detectado:", format_state(state))
                    print("Origen:", origen)
                    print("Destino:", destino)
                    print("Archivo:", nombre_archivo)
                    print("Cantidad de puntos:", cantidad_puntos)

                    print("\nSe solicitara confirmacion manual.")
                    print("La carga NO ejecuta movimientos.")
                    print("No se enviara el comando e1.")

                    try:
                        resultado = cargar_transferencia(
                            origen,
                            destino,
                             confirmar=True
                        )

                        if resultado:
                            print("\nTrayectoria cargada correctamente.")

                        else:
                            print("\nLa trayectoria no fue cargada.")
                        
                    except Exception as error:
                        print("\nERROR al cargar la trayectoria:")
                        print(error)

             # Continuar leyendo la camara.
            ok, next_frame = camera.read()


            if not ok or next_frame is None:
                print("No se pudo leer el siguiente fotograma.")
                break
            frame = next_frame

            
            if not ok or next_frame is None:
                print("No se pudo leer el siguiente fotograma. Se cerrará la cámara.")
                break
            frame = next_frame

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("\nCámara liberada. No se ejecutó ningún movimiento físico.")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Integra la CNN con la política Q-Learning sin accionar el robot."
    )
    parser.add_argument(
        "--verificar",
        action="store_true",
        help="Comprueba el enlace con la Q-table sin abrir la cámara.",
    )
    args = parser.parse_args()

    print("=" * 68)
    print("INTEGRACIÓN CNN + Q-LEARNING - ROBOT DELTA")
    print("=" * 68)
    print("Proyecto:", PROJECT_ROOT)
    print("Tabla Q:", Q_TABLE_PATH)

    try:
        policy = load_q_policy()
        print("\nTABLA Q CARGADA CORRECTAMENTE")
        print("Estados:", len(policy.states))
        print("Acciones dirigidas:", len(policy.actions))
        print("Dimensiones Q-table:", policy.q_table.shape)
        print("Alpha:", policy.alpha)
        print("Gamma:", policy.gamma)
        print("Objetivo:", format_state(policy.target_state))

        print("\nVALIDANDO CATALOGO DE TRANSFERENCIAS")

        if not validar_todas_las_trayectorias():
            print(
                "\nERROR: el catalogo de trayectorias no es valido."
            )
            print("No se iniciara la camara.")
            return 1
        print("\nCatalogo de 12 transferencias disponible.")
            



        if args.verificar:
            return verify_without_camera(policy)
        return run_camera(policy)

    except Exception as exc:
        print("\nERROR:", exc)
        print("No se ha enviado ninguna orden al robot.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
