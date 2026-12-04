
"""
Comunicacion serial para el Robot Delta.

Proyecto: Aprendizaje por Refuerzo - Organizacion de Peones.

Funciones:
- Leer y validar las 12 trayectorias TXT.
- Codificar cada punto en el protocolo binario del Arduino.
- Cargar una trayectoria en la memoria RAM del Arduino.
- Permitir que otro modulo solicite una transferencia.

IMPORTANTE:
Este modulo solamente carga trayectorias.
NO envia el comando e1 y NO ejecuta movimientos.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

try:
    import serial
except ImportError:
    serial = None


# ============================================================
# 1. CONFIGURACION GENERAL
# ============================================================

# Este archivo esta dentro de robot/.
# parents[1] corresponde a la carpeta principal del proyecto.

CARPETA_PROYECTO = Path(__file__).resolve().parents[1]

CARPETA_TRAYECTORIAS = (
    CARPETA_PROYECTO / "trayectorias" / "transferencias"
)

PUERTO_COM = "COM11"
BAUDRATE = 57600

BYTESIZE = 8
PARITY = "N"
STOPBITS = 1

COMMAND_SET_PROGRAM_ARRAY = 0x05
READY_FLAG = b"##"

MAX_PUNTOS = 80

TIMEOUT_READY_S = 5.0
TIMEOUT_LECTURA_S = 0.10
TIMEOUT_ESCRITURA_S = 1.0

ESPERA_INICIO_S = 0.30
ESPERA_CIERRE_RECEPCION_S = 1.30


# ============================================================
# 2. NOMBRES DE LAS 12 TRANSFERENCIAS
# ============================================================

ARCHIVOS_TRAYECTORIAS = [
    f"P{origen}_A_P{destino}.txt"
    for origen in range(1, 5)
    for destino in range(1, 5)
    if origen != destino
]


# ============================================================
# 3. ESTRUCTURA DE UN PUNTO
# ============================================================

@dataclass(frozen=True)
class Punto:

    x: int
    y: int
    z: int
    gripper: int
    delay_ms: int


# ============================================================
# 4. OBTENER LA RUTA DE UNA TRANSFERENCIA
# ============================================================

def obtener_ruta_transferencia(
    origen: str,
    destino: str
) -> Path:

    origen = origen.upper().strip()
    destino = destino.upper().strip()

    posiciones = ("P1", "P2", "P3", "P4")

    if origen not in posiciones:
        raise ValueError(f"Posicion de origen no valida: {origen}")

    if destino not in posiciones:
        raise ValueError(f"Posicion de destino no valida: {destino}")

    if origen == destino:
        raise ValueError("El origen y el destino no pueden ser iguales.")

    nombre = f"{origen}_A_{destino}.txt"

    ruta = CARPETA_TRAYECTORIAS / nombre

    if not ruta.is_file():
        raise FileNotFoundError(
            f"No existe la trayectoria requerida: {ruta}"
        )

    return ruta


# ============================================================
# 5. LECTURA Y VALIDACION DE LOS ARCHIVOS TXT
# ============================================================

def parsear_linea(
    linea: str,
    numero_linea: int
) -> Punto | None:

    contenido = linea.strip()

    # Ignorar lineas vacias y comentarios.
    if not contenido:
        return None

    if contenido.startswith(("#", ";", "//")):
        return None

    # Separadores admitidos: coma, punto y coma,
    # tabulaciones y espacios.
    campos = [
        campo
        for campo in re.split(r"[,;\t\s]+", contenido)
        if campo
    ]

    # Encabezado opcional.
    if campos and campos[0].upper() == "X":
        return None

    if len(campos) != 5:
        raise ValueError(
            f"Linea {numero_linea}: se esperaban 5 campos "
            "X,Y,Z,G,D."
        )

    try:
        x, y, z, gripper, delay_ms = (
            int(campo, 10) for campo in campos
        )

    except ValueError as error:
        raise ValueError(
            f"Linea {numero_linea}: todos los campos "
            "deben ser enteros."
        ) from error

    # Coordenadas: int16 con signo.
    for nombre, valor in (
        ("X", x),
        ("Y", y),
        ("Z", z)
    ):

        if not -32768 <= valor <= 32767:
            raise ValueError(
                f"Linea {numero_linea}: {nombre}={valor} "
                "fuera del rango int16."
            )

    # Gripper: int8 con signo.
    if not -128 <= gripper <= 127:
        raise ValueError(
            f"Linea {numero_linea}: G={gripper} "
            "fuera del rango int8."
        )

    # Delay: uint16 en el paquete.
    # Se conserva el limite 32767 del programa anterior.
    if not 0 <= delay_ms <= 32767:
        raise ValueError(
            f"Linea {numero_linea}: D={delay_ms}. "
            "Debe estar entre 0 y 32767 ms."
        )

    return Punto(
        x=x,
        y=y,
        z=z,
        gripper=gripper,
        delay_ms=delay_ms
    )


def leer_trayectoria(ruta: Path) -> list[Punto]:

    if not ruta.is_file():
        raise FileNotFoundError(
            f"No se encontro el archivo: {ruta}"
        )

    puntos = []

    with ruta.open(
        "r",
        encoding="utf-8-sig"
    ) as archivo:

        for numero_linea, linea in enumerate(
            archivo,
            start=1
        ):

            punto = parsear_linea(
                linea,
                numero_linea
            )

            if punto is not None:
                puntos.append(punto)

                if len(puntos) > MAX_PUNTOS:
                    raise ValueError(
                        f"La trayectoria supera "
                        f"el maximo de {MAX_PUNTOS} puntos."
                    )

    if not puntos:
        raise ValueError(
            f"El archivo {ruta.name} no contiene puntos validos."
        )

    return puntos


# ============================================================
# 6. CODIFICACION BINARIA
# ============================================================

def codificar_punto(punto: Punto) -> bytes:

    """
    Codifica exactamente 9 bytes:

    X: 2 bytes, int16 big-endian.
    Y: 2 bytes, int16 big-endian.
    Z: 2 bytes, int16 big-endian.
    G: 1 byte, int8.
    D: 2 bytes, uint16 big-endian.
    """

    paquete = b"".join(
        (
            punto.x.to_bytes(
                2,
                byteorder="big",
                signed=True
            ),

            punto.y.to_bytes(
                2,
                byteorder="big",
                signed=True
            ),

            punto.z.to_bytes(
                2,
                byteorder="big",
                signed=True
            ),

            punto.gripper.to_bytes(
                1,
                byteorder="big",
                signed=True
            ),

            punto.delay_ms.to_bytes(
                2,
                byteorder="big",
                signed=False
            )
        )
    )

    if len(paquete) != 9:
        raise AssertionError(
            "El paquete debe contener exactamente 9 bytes."
        )

    return paquete


# ============================================================
# 7. VALIDAR LAS 12 TRAYECTORIAS SIN ABRIR EL PUERTO
# ============================================================

def validar_todas_las_trayectorias() -> bool:

    print("\n==============================================")
    print(" VALIDACION DE LAS 12 TRAYECTORIAS")
    print("==============================================")

    print("Carpeta:", CARPETA_TRAYECTORIAS)

    if not CARPETA_TRAYECTORIAS.is_dir():
        print("\nERROR: no existe la carpeta de transferencias.")
        return False

    errores = []
    total_validas = 0

    for nombre in ARCHIVOS_TRAYECTORIAS:

        ruta = CARPETA_TRAYECTORIAS / nombre

        try:
            puntos = leer_trayectoria(ruta)

            # Comprobar tambien la codificacion binaria.
            for punto in puntos:
                codificar_punto(punto)

            total_validas += 1

            print(
                f"OK | {nombre} | "
                f"{len(puntos)} puntos"
            )

        except Exception as error:

            errores.append((nombre, str(error)))

            print(
                f"ERROR | {nombre} | {error}"
            )

    print("\n----------------------------------------------")
    print(f"Trayectorias validas: {total_validas}/12")
    print("----------------------------------------------")

    if errores:
        print("\nSe encontraron errores:")

        for nombre, mensaje in errores:
            print(f"- {nombre}: {mensaje}")

        print("\nVALIDACION NO SUPERADA.")
        return False

    print("\nLas 12 trayectorias superaron")
    print("la validacion de lectura y codificacion.")

    print("\nNo se abrio COM11.")
    print("No se envio informacion al Arduino.")
    print("No se ejecuto ningun movimiento.")

    return True


# ============================================================
# 8. COMUNICACION SERIAL
# ============================================================

def abrir_puerto():

    if serial is None:
        raise RuntimeError(
            "PySerial no esta instalado. "
            "Ejecuta dentro del entorno virtual:\n"
            "python -m pip install pyserial"
        )

    puerto = serial.Serial()

    puerto.port = PUERTO_COM
    puerto.baudrate = BAUDRATE

    puerto.bytesize = serial.EIGHTBITS
    puerto.parity = serial.PARITY_NONE
    puerto.stopbits = serial.STOPBITS_ONE

    puerto.timeout = TIMEOUT_LECTURA_S
    puerto.write_timeout = TIMEOUT_ESCRITURA_S

    # Se conserva la configuracion del programa anterior.
    puerto.dtr = False

    puerto.open()

    return puerto


def escribir_bytes(puerto, datos: bytes):

    escritos = puerto.write(datos)

    puerto.flush()

    if escritos != len(datos):
        raise IOError(
            f"Envio incompleto: {escritos}/{len(datos)} bytes."
        )


def esperar_ready(
    puerto,
    timeout_s: float = TIMEOUT_READY_S
) -> bool:

    limite = time.monotonic() + timeout_s
    anterior = b""

    while time.monotonic() < limite:

        caracter = puerto.read(1)

        if not caracter:
            continue

        if anterior == b"#" and caracter == b"#":
            return True

        anterior = caracter

    return False


# ============================================================
# 9. CARGAR UNA TRAYECTORIA EN EL ARDUINO
# ============================================================

def cargar_trayectoria(
    ruta: Path,
    confirmar: bool = True
) -> bool:

    puntos = leer_trayectoria(ruta)

    print("\n==============================================")
    print(" CARGA DE TRAYECTORIA - ROBOT DELTA")
    print("==============================================")

    print("Archivo:", ruta.name)
    print("Puntos:", len(puntos))
    print(f"Puerto: {PUERTO_COM} @ {BAUDRATE} baudios")

    print("\nATENCION:")
    print("La carga reemplazara el arreglo anterior en la RAM.")
    print("Este programa NO envia e1.")
    print("Este programa NO ejecuta movimientos.")

    if confirmar:

        respuesta = input(
            f"\nEscribe CARGAR {ruta.stem} para continuar: "
        ).strip()

        if respuesta != f"CARGAR {ruta.stem}":
            print("Operacion cancelada.")
            return False

    puerto = None
    carga_completa = False

    try:

        puerto = abrir_puerto()

        print(f"\nPuerto {PUERTO_COM} abierto.")

        time.sleep(ESPERA_INICIO_S)

        puerto.reset_input_buffer()
        puerto.reset_output_buffer()

        # Enviar comando binario 0x05.
        escribir_bytes(
            puerto,
            bytes((COMMAND_SET_PROGRAM_ARRAY,))
        )

        if not esperar_ready(puerto):
            raise TimeoutError(
                "No llego la confirmacion inicial ## del Arduino."
            )

        print("Arduino listo para recibir puntos.")

        for indice, punto in enumerate(
            puntos,
            start=1
        ):

            paquete = codificar_punto(punto)

            escribir_bytes(
                puerto,
                paquete
            )

            if not esperar_ready(puerto):
                raise TimeoutError(
                    "No se recibio ## despues del "
                    f"punto {indice}."
                )

            print(
                f"Punto {indice}/{len(puntos)} "
                "enviado y confirmado."
            )

        print("\nTodos los puntos fueron confirmados.")

        print(
            f"Esperando {ESPERA_CIERRE_RECEPCION_S:.1f} "
            "segundos para finalizar la recepcion..."
        )

        time.sleep(ESPERA_CIERRE_RECEPCION_S)

        carga_completa = True

    except Exception as error:

        print(f"\nERROR durante la carga: {error}")

        print(
            "El arreglo del Arduino podria contener "
            "una carga parcial."
        )

        print("No ejecutes e1.")

    finally:

        if puerto is not None and puerto.is_open:
            puerto.close()
            print(f"Puerto {PUERTO_COM} cerrado.")

    if carga_completa:

        print("\nCARGA FINALIZADA.")
        print("Trayectoria almacenada en la RAM del Arduino.")
        print("No se ejecutaron movimientos.")

        return True

    return False


# ============================================================
# 10. FUNCION PARA EL PLANIFICADOR Q-LEARNING
# ============================================================

def cargar_transferencia(
    origen: str,
    destino: str,
    confirmar: bool = True
) -> bool:

    """
    Permite solicitar una transferencia desde otro modulo.

    Ejemplo:
        cargar_transferencia("P1", "P2")

    Busca automaticamente:
        P1_A_P2.txt

    Por ahora solo carga la trayectoria en el Arduino.
    No ejecuta el movimiento.
    """

    ruta = obtener_ruta_transferencia(
        origen,
        destino
    )

    return cargar_trayectoria(
        ruta,
        confirmar=confirmar
    )


# ============================================================
# 11. INTERFAZ DE CONSOLA
# ============================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Comunicacion serial y carga de trayectorias "
            "del Robot Delta."
        )
    )

    grupo = parser.add_mutually_exclusive_group(
        required=True
    )

    grupo.add_argument(
        "--validar",
        action="store_true",
        help="Valida los 12 archivos sin abrir COM11."
    )

    grupo.add_argument(
        "--cargar",
        metavar="TRANSFERENCIA",
        choices=[
            Path(nombre).stem
            for nombre in ARCHIVOS_TRAYECTORIAS
        ],
        help=(
            "Carga una transferencia, por ejemplo "
            "P1_A_P2. No ejecuta el movimiento."
        )
    )

    argumentos = parser.parse_args()

    if argumentos.validar:

        correcto = validar_todas_las_trayectorias()

        return 0 if correcto else 1

    if argumentos.cargar:

        origen, destino = argumentos.cargar.split("_A_")

        try:

            correcto = cargar_transferencia(
                origen,
                destino,
                confirmar=True
            )

            return 0 if correcto else 1

        except Exception as error:

            print(f"\nERROR: {error}")
            return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
