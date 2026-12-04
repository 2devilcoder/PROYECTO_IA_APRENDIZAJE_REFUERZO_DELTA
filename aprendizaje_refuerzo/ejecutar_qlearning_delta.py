"""Integra CNN + Q-Learning + ejecucion de un plan completo del Robot Delta.

Uso desde la carpeta raiz del proyecto (archivo dentro de aprendizaje_refuerzo/):
    python aprendizaje_refuerzo\\ejecutar_qlearning_delta.py --verificar
    python aprendizaje_refuerzo\\ejecutar_qlearning_delta.py                 # previsualizacion, sin COM
    python aprendizaje_refuerzo\\ejecutar_qlearning_delta.py --ejecutar      # permite ejecutar tras confirmacion

Flujo:
1. Carga y valida la CNN, la tabla Q y los 12 TXT.
2. La camara clasifica P1-P4. Al pulsar C se toma la observacion actual.
3. Se consulta repetidamente la politica Q hasta alcanzar el estado objetivo.
4. Se leen y concatenan, en orden, los puntos originales de los TXT elegidos.
5. Se valida el numero total de puntos antes de abrir COM11.
6. En modo --ejecutar se solicita UNA confirmacion manual para el plan completo.
7. Se carga el arreglo completo una sola vez, se envia e1 una sola vez y se
   espera la confirmacion final ## mediante el byte 0x06.

Este archivo no modifica la CNN, la tabla Q, los TXT ni el firmware.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2


# El archivo esta dentro de aprendizaje_refuerzo/; su carpeta padre es la raiz.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aprendizaje_refuerzo.integrar_cnn_qlearning import (  # noqa: E402
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CONFIDENCE_THRESHOLD,
    DISPLAY_HEIGHT,
    DISPLAY_WIDTH,
    EXPECTED_TARGET,
    POSITIONS,
    VALID_CLASSES,
    WINDOW_NAME,
    format_state,
    load_q_policy,
    recommend_action,
    state_from_predictions,
    validate_observation,
    verify_without_camera,
)
from robot.comunicacion_robot import (  # noqa: E402
    BAUDRATE,
    COMMAND_SET_PROGRAM_ARRAY,
    ESPERA_CIERRE_RECEPCION_S,
    ESPERA_INICIO_S,
    MAX_PUNTOS,
    PUERTO_COM,
    Punto,
    abrir_puerto,
    codificar_punto,
    escribir_bytes,
    esperar_ready,
    leer_trayectoria,
    obtener_ruta_transferencia,
    validar_todas_las_trayectorias,
)
from vision.detector import (  # noqa: E402
    calculate_rois,
    draw_results,
    load_model,
    predict_positions,
)


# Protocolo de ejecucion verificado en el ejecutor anterior.
COMMAND_EXECUTE_ASCII = b"e1"
COMMAND_REQUEST_READY_FLAG = 0x06
ESPERA_TRAS_E1_S = 0.10
TIMEOUT_FIN_EJECUCION_S = 300.0

# Solo se utiliza para limitar ciclos de la politica. El objetivo debe alcanzarse
# antes de repetir un estado o agotar todos los estados disponibles.
MAX_PASOS_PLAN = 20


@dataclass(frozen=True)
class TransferenciaPlan:
    origen: str
    destino: str
    estado_antes: Tuple[str, str, str, str]
    estado_despues: Tuple[str, str, str, str]
    q_value: float
    ruta: Path
    puntos: Tuple[Punto, ...]


@dataclass(frozen=True)
class PlanCompleto:
    estado_inicial: Tuple[str, str, str, str]
    estado_objetivo: Tuple[str, str, str, str]
    transferencias: Tuple[TransferenciaPlan, ...]
    puntos_concatenados: Tuple[Punto, ...]
    nombre: str


class ErrorPlan(RuntimeError):
    """Error que impide enviar el plan al Arduino."""


def construir_plan_completo(estado_inicial: Tuple[str, str, str, str], policy) -> PlanCompleto:
    """Sigue la mejor accion Q hasta el objetivo y concatena los TXT sin alterarlos."""
    estado_actual = tuple(str(v).upper() for v in estado_inicial)

    if len(estado_actual) != 4 or any(v not in VALID_CLASSES for v in estado_actual):
        raise ErrorPlan(f"Estado inicial no valido: {estado_inicial}")
    if estado_actual not in policy.state_to_index:
        raise ErrorPlan(
            "La observacion de la CNN no esta incluida en los estados de la tabla Q: "
            f"{estado_actual}"
        )

    if estado_actual == policy.target_state:
        return PlanCompleto(
            estado_inicial=estado_actual,
            estado_objetivo=policy.target_state,
            transferencias=tuple(),
            puntos_concatenados=tuple(),
            nombre="QLEARNING_OBJETIVO_YA_CUMPLIDO",
        )

    transferencias: List[TransferenciaPlan] = []
    todos_los_puntos: List[Punto] = []
    estados_visitados = {estado_actual}

    for _ in range(min(MAX_PASOS_PLAN, len(policy.states))):
        decision = recommend_action(estado_actual, policy)

        if decision.get("status") == "target":
            break
        if decision.get("status") != "action":
            raise ErrorPlan(
                "La politica Q no pudo seleccionar una accion valida: "
                f"{decision.get('message', decision.get('status'))}"
            )

        indice_origen = int(decision["origin"])
        indice_destino = int(decision["destination"])
        if not (0 <= indice_origen < 4 and 0 <= indice_destino < 4):
            raise ErrorPlan(f"Indices de accion fuera de rango: {decision}")

        origen = POSITIONS[indice_origen]
        destino = POSITIONS[indice_destino]

        if estado_actual[indice_origen] == "VACIO":
            raise ErrorPlan(f"Accion ilegal: {origen} esta vacio.")
        if estado_actual[indice_destino] != "VACIO":
            raise ErrorPlan(f"Accion ilegal: {destino} no esta vacio.")

        valores_siguientes = list(estado_actual)
        valores_siguientes[indice_destino] = valores_siguientes[indice_origen]
        valores_siguientes[indice_origen] = "VACIO"
        estado_siguiente = tuple(valores_siguientes)

        if estado_siguiente in estados_visitados:
            raise ErrorPlan(
                "La politica Q produjo un ciclo. Se bloquea el plan para evitar "
                "movimientos repetidos."
            )

        ruta = obtener_ruta_transferencia(origen, destino)
        puntos = tuple(leer_trayectoria(ruta))
        if not puntos:
            raise ErrorPlan(f"La trayectoria {ruta.name} no contiene puntos.")

        transferencia = TransferenciaPlan(
            origen=origen,
            destino=destino,
            estado_antes=estado_actual,
            estado_despues=estado_siguiente,
            q_value=float(decision["q_value"]),
            ruta=ruta,
            puntos=puntos,
        )
        transferencias.append(transferencia)
        todos_los_puntos.extend(puntos)

        estado_actual = estado_siguiente
        estados_visitados.add(estado_actual)

        if estado_actual == policy.target_state:
            break

    if estado_actual != policy.target_state:
        raise ErrorPlan(
            "La secuencia Q no alcanzo el objetivo dentro del limite de pasos. "
            f"Estado final calculado: {estado_actual}; objetivo: {policy.target_state}"
        )

    if not transferencias:
        raise ErrorPlan("El plan no contiene transferencias, aunque el objetivo no se habia alcanzado.")

    total_puntos = len(todos_los_puntos)
    if not 1 <= total_puntos <= MAX_PUNTOS:
        raise ErrorPlan(
            f"Plan bloqueado: contiene {total_puntos} puntos; el limite del Arduino "
            f"es {MAX_PUNTOS}. No se abrira {PUERTO_COM}."
        )

    nombre = "QLEARNING_" + "_".join(
        f"{paso.origen}_{paso.destino}" for paso in transferencias
    )

    return PlanCompleto(
        estado_inicial=tuple(str(v) for v in estado_inicial),
        estado_objetivo=policy.target_state,
        transferencias=tuple(transferencias),
        puntos_concatenados=tuple(todos_los_puntos),
        nombre=nombre,
    )


def mostrar_plan(plan: PlanCompleto) -> None:
    """Imprime la ruta completa, los TXT y el total de puntos."""
    print("\n" + "=" * 68)
    print(" PLAN COMPLETO GENERADO POR Q-LEARNING")
    print("=" * 68)
    print("Estado inicial:", format_state(plan.estado_inicial))
    print("Estado objetivo:", format_state(plan.estado_objetivo))
    print("Transferencias:", len(plan.transferencias))

    for indice, paso in enumerate(plan.transferencias, start=1):
        print(f"\n{indice}. {paso.origen} -> {paso.destino}")
        print("   Estado resultante:", format_state(paso.estado_despues))
        print(f"   Valor Q: {paso.q_value:.4f}")
        print("   Archivo:", paso.ruta.name)
        print("   Puntos:", len(paso.puntos))

    print("\nRESUMEN DE CONCATENACION")
    for indice, paso in enumerate(plan.transferencias, start=1):
        print(f"{indice}. {paso.ruta.name}: {len(paso.puntos)} puntos")
    print("Total de puntos concatenados:", len(plan.puntos_concatenados))
    print(f"Limite Arduino: {MAX_PUNTOS}")
    print("Puntos originales conservados: SI")
    print("Se agregaron puntos entre archivos: NO")
    print("Estado final calculado:", format_state(plan.estado_objetivo))
    print("Validacion del plan: CORRECTA")
    print("Nombre de confirmacion:", plan.nombre)


def cargar_plan_en_puerto(puerto, puntos: Tuple[Punto, ...], nombre_plan: str) -> None:
    """Carga una sola secuencia concatenada en el arreglo RAM del Arduino."""
    if not 1 <= len(puntos) <= MAX_PUNTOS:
        raise ValueError(
            f"Cantidad de puntos no valida: {len(puntos)} (maximo {MAX_PUNTOS})."
        )

    time.sleep(ESPERA_INICIO_S)
    puerto.reset_input_buffer()
    puerto.reset_output_buffer()

    escribir_bytes(puerto, bytes((COMMAND_SET_PROGRAM_ARRAY,)))
    if not esperar_ready(puerto):
        raise TimeoutError("El Arduino no envio la confirmacion inicial ##.")

    print("Arduino listo para recibir el plan completo.")

    for indice, punto in enumerate(puntos, start=1):
        paquete = codificar_punto(punto)
        if len(paquete) != 9:
            raise AssertionError("El paquete de un punto no contiene 9 bytes.")

        escribir_bytes(puerto, paquete)
        if not esperar_ready(puerto):
            raise TimeoutError(
                f"No se recibio ## despues del punto {indice}/{len(puntos)}."
            )
        print(f"Punto {indice}/{len(puntos)} cargado y confirmado.")

    print("Todos los puntos del plan fueron confirmados por el Arduino.")
    print(
        f"Esperando {ESPERA_CIERRE_RECEPCION_S:.1f} s para que el firmware "
        "salga del modo de carga..."
    )
    time.sleep(ESPERA_CIERRE_RECEPCION_S)
    print(f"Plan {nombre_plan} almacenado en la RAM del Arduino.")


def ejecutar_y_esperar_fin(puerto, nombre_plan: str) -> None:
    """Envia una sola orden e1 y espera ## tras solicitarlo con 0x06."""
    print(f"\nEnviando UNA orden de ejecucion para {nombre_plan}: e1")
    escribir_bytes(puerto, COMMAND_EXECUTE_ASCII)

    time.sleep(ESPERA_TRAS_E1_S)

    print("Enviando byte 0x06 para solicitar confirmacion de finalizacion.")
    escribir_bytes(puerto, bytes((COMMAND_REQUEST_READY_FLAG,)))
    print(
        "Esperando ##. El firmware procesara esta solicitud cuando "
        "execute_moves() haya terminado."
    )

    if not esperar_ready(puerto, timeout_s=TIMEOUT_FIN_EJECUCION_S):
        raise TimeoutError(
            "No se recibio ## dentro del tiempo limite. No se puede confirmar "
            "si el plan termino. No envies otra trayectoria ni otro e1; "
            "comprueba primero el estado fisico del robot."
        )

    print("\nCONFIRMACION RECIBIDA: el Arduino volvio a procesar comandos.")
    print(f"Ejecucion de {nombre_plan} finalizada segun el protocolo.")


def ejecutar_plan_con_confirmacion(plan: PlanCompleto) -> int:
    """Solicita una confirmacion para el plan completo y lo ejecuta una vez."""
    if not plan.transferencias:
        print("El objetivo ya estaba cumplido. No se abrira el puerto ni se movera el robot.")
        return 0

    # Revalidar inmediatamente antes de pedir confirmacion y abrir COM.
    if len(plan.puntos_concatenados) > MAX_PUNTOS:
        print("ERROR: el plan supera MAX_PUNTOS. No se abrira el puerto.")
        return 1

    mostrar_plan(plan)
    print("\nATENCION ANTES DE EJECUTAR")
    print("- Verifica que el area de trabajo este despejada.")
    print("- Mantente fuera del alcance del robot.")
    print("- Ten accesible el medio fisico de parada o corte de alimentacion.")
    print("- Se cargara una sola secuencia y se enviara un solo e1.")
    print("- Si se pierde la confirmacion final, no repitas la orden.")

    frase_confirmacion = f"EJECUTAR {plan.nombre}"
    respuesta = input(
        f"\nPara cargar y ejecutar TODO el plan una sola vez, escribe exactamente:\n"
        f"{frase_confirmacion}\n> "
    ).strip()

    if respuesta != frase_confirmacion:
        print("\nOperacion cancelada. No se abrira COM11 y no se enviara e1.")
        return 0

    puerto = None
    ejecucion_iniciada = False

    try:
        # El puerto se abre unicamente despues de la confirmacion completa.
        puerto = abrir_puerto()
        print(f"\nPuerto {PUERTO_COM} abierto correctamente ({BAUDRATE} baudios).")

        cargar_plan_en_puerto(
            puerto,
            plan.puntos_concatenados,
            plan.nombre,
        )

        print("\nPLAN CARGADO; AUN NO SE HA EJECUTADO.")
        # La confirmacion escrita arriba autoriza la secuencia completa;
        # no se solicita una segunda confirmacion para enviar e1.
        ejecucion_iniciada = True
        ejecutar_y_esperar_fin(puerto, plan.nombre)

    except Exception as error:
        print(f"\nERROR durante la comunicacion: {error}")
        if ejecucion_iniciada:
            print(
                "ATENCION: se intento enviar e1, pero no se obtuvo una "
                "confirmacion fiable de finalizacion. No repitas el plan; "
                "comprueba primero el estado fisico del robot."
            )
        else:
            print(
                "La ejecucion no fue iniciada por este programa. La RAM del "
                "Arduino podria contener una carga parcial; no envies e1."
            )
        return 1

    finally:
        if puerto is not None and puerto.is_open:
            puerto.close()
            print(f"Puerto {PUERTO_COM} cerrado.")

    print("\nPROCESO COMPLETADO.")
    print(f"Se cargaron {len(plan.puntos_concatenados)} puntos en una sola carga.")
    print(f"Se ejecuto una vez el plan de {len(plan.transferencias)} transferencias.")
    print("Se recibio la confirmacion final ##.")
    return 0


def ejecutar_solo_previsualizacion(plan: PlanCompleto) -> int:
    """Muestra el plan calculado sin abrir el puerto serial."""
    mostrar_plan(plan)
    print("\nMODO PREVISUALIZACION: no se abrira COM11 ni se enviara informacion.")
    print("Para habilitar la ejecucion fisica, inicia el programa con --ejecutar.")
    return 0


def run_camera(policy, permitir_ejecucion: bool) -> int:
    """Muestra la CNN continuamente y planifica al pulsar C."""
    print("\nCARGANDO CNN Y PREPARANDO LA CAMARA")
    model, idx_to_class, input_width, input_height = load_model()

    if set(idx_to_class.values()) != VALID_CLASSES:
        raise ValueError(
            "Las clases de la CNN no coinciden con las esperadas. "
            f"Esperadas: {sorted(VALID_CLASSES)}; encontradas: {sorted(idx_to_class.values())}"
        )

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"No se pudo abrir la camara con indice {CAMERA_INDEX}. "
            "Comprueba que la Logitech este conectada y libre."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    modo = "EJECUCION HABILITADA" if permitir_ejecucion else "SOLO PREVISUALIZACION"
    print(f"Camara: indice {CAMERA_INDEX}; resolucion solicitada {CAMERA_WIDTH}x{CAMERA_HEIGHT}")
    print(f"Umbral minimo CNN: {CONFIDENCE_THRESHOLD * 100:.0f}%")
    print("Modo:", modo)
    print("Presiona C para calcular la ruta completa con la observacion actual.")
    print("Presiona Q para salir.")

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)
        ultima_clave = None

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("La camara no entrego un fotograma valido.")

            alto, ancho = frame.shape[:2]
            scaled_rois = calculate_rois(ancho, alto)
            results = predict_positions(
                model=model,
                frame=frame,
                scaled_rois=scaled_rois,
                idx_to_class=idx_to_class,
                input_width=input_width,
                input_height=input_height,
            )
            display, _counts = draw_results(frame, scaled_rois, results)
            valido, mensaje = validate_observation(results)

            if valido:
                estado = state_from_predictions(results)
                clave = (estado, True)
                recomendacion = "OBSERVACION VALIDA - PRESIONA C PARA PLANIFICAR"
            else:
                estado = None
                clave = (False, mensaje)
                recomendacion = "BLOQUEADO: " + mensaje

            if clave != ultima_clave:
                print("\nOBSERVACION DE LA CNN")
                for posicion in POSITIONS:
                    resultado = results[posicion]
                    print(
                        f"{posicion}: {resultado['class']} "
                        f"({float(resultado['confidence']) * 100:.2f}%)"
                    )
                if estado is not None:
                    print("Estado:", format_state(estado))
                else:
                    print("Observacion bloqueada:", mensaje)
                ultima_clave = clave

            banda = 78
            cv2.rectangle(
                display,
                (0, display.shape[0] - banda),
                (display.shape[1], display.shape[0]),
                (20, 20, 20),
                -1,
            )
            cv2.putText(
                display,
                recomendacion[:110],
                (15, display.shape[0] - 43),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            pie = "C: PLAN COMPLETO | Q: SALIR | " + modo
            cv2.putText(
                display,
                pie[:115],
                (15, display.shape[0] - 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
            display_resized = cv2.resize(
                display,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
            cv2.imshow(WINDOW_NAME, display_resized)
            tecla = cv2.waitKey(1) & 0xFF

            if tecla == ord("q"):
                print("\nSalida solicitada. No se abrio COM11.")
                return 0

            if tecla == ord("c"):
                if not valido or estado is None:
                    print("\nPLANIFICACION BLOQUEADA:", mensaje)
                    continue

                try:
                    plan = construir_plan_completo(estado, policy)
                except Exception as error:
                    print("\nERROR AL CONSTRUIR EL PLAN:", error)
                    print("No se abrira COM11 ni se enviara ninguna orden.")
                    continue

                # Cerrar la camara antes de la consola/serial. La observacion
                # usada para el plan es el fotograma clasificado al pulsar C.
                camera.release()
                cv2.destroyAllWindows()

                if permitir_ejecucion:
                    return ejecutar_plan_con_confirmacion(plan)
                return ejecutar_solo_previsualizacion(plan)

    finally:
        if camera.isOpened():
            camera.release()
        cv2.destroyAllWindows()
        print("\nCamara liberada.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ejecucion de un plan completo CNN + Q-Learning para Robot Delta."
    )
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument(
        "--verificar",
        action="store_true",
        help="Valida CNN y politica Q sin abrir la camara ni conectar el robot.",
    )
    grupo.add_argument(
        "--ejecutar",
        action="store_true",
        help="Habilita la ejecucion fisica tras una confirmacion manual unica.",
    )
    args = parser.parse_args()

    print("=" * 68)
    print("CNN + Q-LEARNING + ROBOT DELTA")
    print("=" * 68)
    print("Proyecto:", PROJECT_ROOT)
    print("Tabla Q:", PROJECT_ROOT / "resultados" / "q_table_delta.npz")
    print("Puerto configurado:", PUERTO_COM, "@", BAUDRATE)
    print("Capacidad maxima Arduino:", MAX_PUNTOS, "puntos")

    try:
        policy = load_q_policy()
        print("\nTabla Q cargada correctamente.")
        print("Estados:", len(policy.states))
        print("Acciones dirigidas:", len(policy.actions))
        print("Dimensiones Q-table:", policy.q_table.shape)
        print("Objetivo:", format_state(policy.target_state))

        if tuple(policy.target_state) != tuple(EXPECTED_TARGET):
            raise ValueError("El objetivo de la tabla Q no coincide con el esperado.")

        print("\nVALIDANDO LAS 12 TRAYECTORIAS")
        if not validar_todas_las_trayectorias():
            raise ErrorPlan("El catalogo de transferencias no supero la validacion.")
        print("Catalogo de transferencias validado.")

        if args.verificar:
            print("\nMODO VERIFICACION: no se abrira la camara ni COM11.")
            return verify_without_camera(policy)

        return run_camera(policy, permitir_ejecucion=args.ejecutar)

    except KeyboardInterrupt:
        print("\nInterrupcion solicitada. No se iniciaran nuevas operaciones.")
        return 130
    except Exception as error:
        print("\nERROR:", error)
        print("No se ha enviado ninguna orden al robot por este programa.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
