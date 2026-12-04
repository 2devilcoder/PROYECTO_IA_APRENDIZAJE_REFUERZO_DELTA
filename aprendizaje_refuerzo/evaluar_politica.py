"""
Evaluador de la política aprendida por Q-Learning para el robot Delta.

Ubicación esperada:
    aprendizaje_refuerzo/evaluar_politica.py

Ejecución desde la carpeta principal del proyecto:
    python aprendizaje_refuerzo\\evaluar_politica.py

Este programa SOLO LEE resultados/q_table_delta.npz.
No entrena, no modifica la Q-table y no sobrescribe el historial.
"""

from collections import deque
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
Q_PATH = ROOT / "resultados" / "q_table_delta.npz"
VACIO = "VACIO"
N_POSICIONES = 4


def mostrar_estado(estado):
    return " | ".join(f"P{i + 1}={valor}" for i, valor in enumerate(estado))


def nombre_accion(accion):
    origen, destino = accion
    return f"MOVER(P{origen + 1} -> P{destino + 1})"


def cargar_datos():
    if not Q_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró la tabla Q:\n{Q_PATH}\n"
            "Verifica que exista resultados\\q_table_delta.npz."
        )

    with np.load(Q_PATH, allow_pickle=False) as archivo:
        claves_requeridas = {
            "q_table", "states", "actions", "target_state", "alpha", "gamma"
        }
        faltantes = claves_requeridas.difference(archivo.files)
        if faltantes:
            raise ValueError(
                "La Q-table no contiene estas claves requeridas: "
                + ", ".join(sorted(faltantes))
            )

        q_table = np.asarray(archivo["q_table"], dtype=float)
        states = np.asarray(archivo["states"]).astype(str)
        raw_actions = np.asarray(archivo["actions"], dtype=int)
        target_state = tuple(
            np.asarray(archivo["target_state"]).astype(str).tolist()
        )
        alpha = float(np.asarray(archivo["alpha"]).item())
        gamma = float(np.asarray(archivo["gamma"]).item())

    if states.ndim != 2 or states.shape[1] != N_POSICIONES:
        raise ValueError(
            f"Forma inesperada de states: {states.shape}. "
            "Se esperaba una matriz con cuatro posiciones por estado."
        )
    if raw_actions.ndim != 2 or raw_actions.shape[1] != 2:
        raise ValueError(
            f"Forma inesperada de actions: {raw_actions.shape}. "
            "Se esperaba una matriz de acciones origen-destino."
        )
    if q_table.shape != (len(states), len(raw_actions)):
        raise ValueError(
            f"Dimensiones incompatibles: q_table={q_table.shape}, "
            f"states={states.shape}, actions={raw_actions.shape}."
        )
    if not np.isfinite(q_table).all():
        raise ValueError("La tabla Q contiene valores NaN o infinitos.")

    # Admite índices de posición guardados desde 0 o desde 1.
    min_indice = int(raw_actions.min())
    max_indice = int(raw_actions.max())
    if min_indice == 0 and max_indice == N_POSICIONES - 1:
        actions = raw_actions.copy()
    elif min_indice == 1 and max_indice == N_POSICIONES:
        actions = raw_actions - 1
    else:
        raise ValueError(
            "No se pudo interpretar la numeración de las acciones. "
            f"Índices encontrados: mínimo={min_indice}, máximo={max_indice}."
        )

    acciones_esperadas = {
        (origen, destino)
        for origen in range(N_POSICIONES)
        for destino in range(N_POSICIONES)
        if origen != destino
    }
    acciones_guardadas = {tuple(map(int, accion)) for accion in actions}
    if len(acciones_guardadas) != len(actions):
        raise ValueError("El archivo contiene acciones duplicadas.")
    if acciones_guardadas != acciones_esperadas:
        raise ValueError(
            "Las acciones guardadas no corresponden a los 12 movimientos "
            "dirigidos posibles entre cuatro posiciones."
        )

    estados = [tuple(fila.tolist()) for fila in states]
    if len(set(estados)) != len(estados):
        raise ValueError("La lista de estados contiene configuraciones duplicadas.")
    if target_state not in set(estados):
        raise ValueError("El estado objetivo no aparece en la lista de estados.")

    inventario_objetivo = sorted(target_state)
    for numero, estado in enumerate(estados, start=1):
        if sorted(estado) != inventario_objetivo:
            raise ValueError(
                f"El estado {numero} no conserva el mismo inventario "
                "de piezas que el estado objetivo."
            )

    return q_table, estados, actions, target_state, alpha, gamma


def obtener_acciones_validas(estado, actions):
    validas = []
    for indice, (origen, destino) in enumerate(actions):
        origen, destino = int(origen), int(destino)
        if estado[origen] != VACIO and estado[destino] == VACIO:
            validas.append(indice)
    return validas


def aplicar_accion(estado, accion):
    origen, destino = map(int, accion)
    if estado[origen] == VACIO:
        raise ValueError("No se puede mover una posición vacía.")
    if estado[destino] != VACIO:
        raise ValueError("El destino no está vacío.")
    siguiente = list(estado)
    siguiente[destino] = siguiente[origen]
    siguiente[origen] = VACIO
    return tuple(siguiente)


def construir_mapa_estados(estados):
    return {estado: indice for indice, estado in enumerate(estados)}


def distancia_optima(inicio, objetivo, actions, estados_validos):
    """Calcula la distancia mínima mediante búsqueda en anchura (BFS)."""
    if inicio == objetivo:
        return 0
    cola = deque([(inicio, 0)])
    visitados = {inicio}
    while cola:
        estado, distancia = cola.popleft()
        for indice_accion in obtener_acciones_validas(estado, actions):
            siguiente = aplicar_accion(estado, actions[indice_accion])
            if siguiente not in estados_validos:
                continue
            if siguiente == objetivo:
                return distancia + 1
            if siguiente not in visitados:
                visitados.add(siguiente)
                cola.append((siguiente, distancia + 1))
    return None


def elegir_accion_greedy(indice_estado, estado, q_table, actions):
    """Elige la acción válida de mayor Q; los empates siguen el orden guardado."""
    validas = obtener_acciones_validas(estado, actions)
    if not validas:
        return None, validas, None
    valores = q_table[indice_estado, validas]
    posicion_mejor = int(np.argmax(valores))
    indice_elegido = validas[posicion_mejor]
    valor_elegido = float(q_table[indice_estado, indice_elegido])
    return indice_elegido, validas, valor_elegido


def evaluar_recorrido(
    inicio, objetivo, q_table, estados, actions, mapa_estados, max_pasos=50
):
    estado = inicio
    ruta = []
    visitados = {estado}
    motivo = "límite de pasos"

    for _ in range(max_pasos):
        if estado == objetivo:
            motivo = "objetivo alcanzado"
            break
        indice_estado = mapa_estados.get(estado)
        if indice_estado is None:
            motivo = "estado no reconocido"
            break
        indice_accion, _, _ = elegir_accion_greedy(
            indice_estado, estado, q_table, actions
        )
        if indice_accion is None:
            motivo = "sin acciones válidas"
            break
        accion = tuple(map(int, actions[indice_accion]))
        siguiente = aplicar_accion(estado, accion)
        ruta.append((accion, siguiente))
        if siguiente not in mapa_estados:
            motivo = "el movimiento produjo un estado desconocido"
            break
        if siguiente in visitados and siguiente != objetivo:
            motivo = "ciclo detectado"
            estado = siguiente
            break
        visitados.add(siguiente)
        estado = siguiente

    if estado == objetivo:
        motivo = "objetivo alcanzado"
    return estado == objetivo, ruta, motivo


def main():
    print("=" * 68)
    print("EVALUADOR DE LA POLÍTICA Q-LEARNING - ROBOT DELTA")
    print("=" * 68)
    print(f"Archivo leído: {Q_PATH}")

    q_table, estados, actions, objetivo, alpha, gamma = cargar_datos()
    mapa_estados = construir_mapa_estados(estados)
    conjunto_estados = set(estados)

    print("\nDATOS CARGADOS")
    print(f"Estados: {len(estados)}")
    print(f"Acciones dirigidas: {len(actions)}")
    print(f"Dimensiones Q-table: {q_table.shape}")
    print(f"Alpha guardado: {alpha}")
    print(f"Gamma guardado: {gamma}")
    print(f"Objetivo: {mostrar_estado(objetivo)}")

    print("\n" + "=" * 68)
    print("1. POLÍTICA GREEDY PARA LAS 12 CONFIGURACIONES")
    print("=" * 68)

    for numero, estado in enumerate(estados, start=1):
        print(f"\nCONFIGURACIÓN {numero:02d}")
        print(mostrar_estado(estado))
        if estado == objetivo:
            print("Acciones válidas: ninguna (el objetivo ya está cumplido).")
            print("Acción elegida: ninguna.")
            continue

        indice_estado = mapa_estados[estado]
        indice_elegido, validas, valor_elegido = elegir_accion_greedy(
            indice_estado, estado, q_table, actions
        )
        if not validas:
            print("ERROR: esta configuración no tiene acciones válidas.")
            continue

        print("Acciones válidas:")
        for indice_accion in validas:
            accion = tuple(map(int, actions[indice_accion]))
            valor_q = float(q_table[indice_estado, indice_accion])
            marca = "  <-- ELEGIDA" if indice_accion == indice_elegido else ""
            print(f"  {nombre_accion(accion):18s} Q={valor_q:10.4f}{marca}")

        accion_elegida = tuple(map(int, actions[indice_elegido]))
        empatadas = [
            i for i in validas
            if np.isclose(
                q_table[indice_estado, i], valor_elegido,
                rtol=1e-10, atol=1e-12
            )
        ]
        if len(empatadas) > 1:
            print(
                f"  Nota: hay {len(empatadas)} acciones empatadas en el mayor "
                "valor Q; se seleccionó la primera del orden guardado."
            )
        print(
            f"Acción elegida por el agente: {nombre_accion(accion_elegida)} "
            f"(Q={valor_elegido:.4f})"
        )

    print("\n" + "=" * 68)
    print("2. COMPROBACIÓN DE RUTAS DESDE LAS 12 CONFIGURACIONES")
    print("=" * 68)

    exitos = 0
    optimas = 0
    evaluadas = 0

    for numero, inicio in enumerate(estados, start=1):
        print(f"\nINICIO {numero:02d}: {mostrar_estado(inicio)}")
        if inicio == objetivo:
            print("  Ya se encuentra en el objetivo: 0 movimientos.")
            exitos += 1
            optimas += 1
            evaluadas += 1
            continue

        distancia = distancia_optima(
            inicio, objetivo, actions, conjunto_estados
        )
        exito, ruta, motivo = evaluar_recorrido(
            inicio, objetivo, q_table, estados, actions, mapa_estados
        )
        evaluadas += 1
        if exito:
            exitos += 1
        longitud = len(ruta)
        es_optima = exito and distancia is not None and longitud == distancia
        if es_optima:
            optimas += 1

        for paso, (accion, siguiente) in enumerate(ruta, start=1):
            print(f"  Paso {paso}: {nombre_accion(accion)}")
            print(f"       -> {mostrar_estado(siguiente)}")

        print(f"  Resultado: {motivo}")
        print(f"  Movimientos realizados: {longitud}")
        print(f"  Distancia óptima calculada: {distancia}")
        if exito and es_optima:
            print("  Verificación: ÉXITO Y RUTA ÓPTIMA")
        elif exito:
            print("  Verificación: ÉXITO, PERO LA RUTA NO ES ÓPTIMA")
        else:
            print("  Verificación: NO ALCANZÓ EL OBJETIVO")

    print("\n" + "=" * 68)
    print("3. RESUMEN DE LA EVALUACIÓN")
    print("=" * 68)
    print(f"Configuraciones evaluadas: {evaluadas}/{len(estados)}")
    print(f"Configuraciones que alcanzaron el objetivo: {exitos}/{evaluadas}")
    print(f"Rutas óptimas: {optimas}/{evaluadas}")
    tasa_exito = 100.0 * exitos / evaluadas if evaluadas else 0.0
    tasa_optimalidad = 100.0 * optimas / evaluadas if evaluadas else 0.0
    print(f"Tasa de éxito: {tasa_exito:.2f}%")
    print(f"Tasa de optimalidad: {tasa_optimalidad:.2f}%")

    if exitos == evaluadas and optimas == evaluadas:
        print("\nRESULTADO: la política guardada resuelve todas las configuraciones")
        print("y todas las rutas evaluadas tienen longitud óptima.")
    elif exitos == evaluadas:
        print("\nRESULTADO: la política alcanza el objetivo desde todas las")
        print("configuraciones, pero hay rutas que no son óptimas.")
    else:
        print("\nRESULTADO: la política todavía no resuelve todas las")
        print("configuraciones. Conviene revisar la tabla Q y el entrenamiento.")

    print("\nNo se modificó la Q-table ni el historial de entrenamiento.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nERROR DURANTE LA EVALUACIÓN")
        print(f"{type(error).__name__}: {error}")
        sys.exit(1)
