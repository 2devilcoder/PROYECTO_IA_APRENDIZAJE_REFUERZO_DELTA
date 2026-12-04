
# ============================================================
# CONFIGURACION DEL ROBOT DELTA
# Proyecto: Aprendizaje por Refuerzo - Organizacion de Peones
# ============================================================

# IMPORTANTE:
# Este archivo contiene parametros y coordenadas de referencia.
# No genera ni ejecuta movimientos del robot.
#
# Las trayectorias nuevas se diseñaran y validaran por separado.
# No se deben considerar las aproximaciones y elevaciones como
# recorridos fisicamente seguros hasta comprobarlas.


# ============================================================
# 1. CONFIGURACION DEL GRIPPER
# ============================================================

GRIPPER_ABIERTO = -1
GRIPPER_CERRADO = 25

ESPERA_APERTURA_MS = 1500
ESPERA_CIERRE_MS = 1500
ESPERA_DESPUES_ELEVAR_MS = 300


# ============================================================
# 2. CONFIGURACION DE COMUNICACION
# ============================================================

# Se asignara cuando comprobemos el puerto Bluetooth actual.
PUERTO_BLUETOOTH = None

BAUDRATE = 57600

# Limite heredado de la configuracion anterior.
# Debe verificarse contra el firmware antes de generar TXT.
MAX_PUNTOS_TRAYECTORIA = 80


# ============================================================
# 3. POSICIONES FISICAS DE LOS CUATRO ESPACIOS
# ============================================================

# Las coordenadas de recogida proceden del proyecto anterior.
# Se conservan como referencias de contacto con los peones.
#
# Las aproximaciones y elevaciones tambien proceden del
# proyecto anterior, pero NO son trayectorias nuevas validadas.
#
# No ejecutar movimientos basandose unicamente en estos datos.

PUNTOS_RECOGIDA = {

    "P1": {
        "aproximacion": [
            (-94, 0, 20)
        ],
        "recogida": (-94, 0, -40),
        "elevacion": (-94, 0, 30)
    },

    "P2": {
        "aproximacion": [
            (-54, 0, 30),
            (-34, 0, -35)
        ],
        "recogida": (-34, 0, -45),
        "elevacion": (-34, 0, 25)
    },

    "P3": {
        "aproximacion": [
            (46, 0, 25),
            (26, 0, -15)
        ],
        "recogida": (36, 0, -45),
        "elevacion": (36, 0, 25)
    },

    "P4": {
        "aproximacion": [
            (116, 0, 25),
            (106, 0, -5)
        ],
        "recogida": (92, 0, -32),
        "elevacion": (92, 0, 38)
    }

}


# ============================================================
# 4. VALIDACION ESTRUCTURAL DE LA CONFIGURACION
# ============================================================

def validar_punto(punto):
    """Comprueba que una coordenada tenga tres valores numericos."""

    if not isinstance(punto, (tuple, list)):
        return False

    if len(punto) != 3:
        return False

    for valor in punto:
        if not isinstance(valor, (int, float)):
            return False

    return True


def validar_configuracion():

    print("\n========================================")
    print(" CONFIGURACION DEL ROBOT DELTA")
    print("========================================")

    errores = []

    # Comprobar gripper
    print("\nGRIPPER")
    print("Abierto:", GRIPPER_ABIERTO)
    print("Cerrado:", GRIPPER_CERRADO)
    print("Espera apertura:", ESPERA_APERTURA_MS, "ms")
    print("Espera cierre:", ESPERA_CIERRE_MS, "ms")
    print("Espera despues de elevar:",
          ESPERA_DESPUES_ELEVAR_MS, "ms")

    # Comprobar comunicacion
    print("\nCOMUNICACION")
    print("Puerto Bluetooth:", PUERTO_BLUETOOTH)
    print("Baudrate:", BAUDRATE)
    print("Maximo provisional de puntos:",
          MAX_PUNTOS_TRAYECTORIA)

    if BAUDRATE <= 0:
        errores.append("Baudrate no valido.")

    if MAX_PUNTOS_TRAYECTORIA <= 0:
        errores.append("Limite de puntos no valido.")

    # Comprobar posiciones
    print("\nPOSICIONES DE RECOGIDA")

    posiciones_esperadas = ("P1", "P2", "P3", "P4")

    for posicion in posiciones_esperadas:

        if posicion not in PUNTOS_RECOGIDA:
            errores.append(
                f"Falta la configuracion de {posicion}."
            )
            continue

        datos = PUNTOS_RECOGIDA[posicion]

        print(f"\n{posicion}")
        print("  Aproximacion:", datos["aproximacion"])
        print("  Recogida:", datos["recogida"])
        print("  Elevacion:", datos["elevacion"])

        if not validar_punto(datos["recogida"]):
            errores.append(
                f"Coordenada de recogida invalida en {posicion}."
            )

        if not validar_punto(datos["elevacion"]):
            errores.append(
                f"Coordenada de elevacion invalida en {posicion}."
            )

        for punto in datos["aproximacion"]:
            if not validar_punto(punto):
                errores.append(
                    f"Aproximacion invalida en {posicion}."
                )

    # Resultado
    print("\n========================================")

    if errores:
        print("SE ENCONTRARON ERRORES:")

        for error in errores:
            print("-", error)

        print("========================================")
        return False

    print("Configuracion estructural correcta.")
    print("========================================")

    print("\nADVERTENCIA:")
    print("Las coordenadas son referencias.")
    print("No se han validado trayectorias nuevas.")
    print("No se ha comprobado la cinematica ni")
    print("los limites fisicos de movimiento.")
    print("No se ha ejecutado ningun movimiento.")

    return True


if __name__ == "__main__":
    validar_configuracion()