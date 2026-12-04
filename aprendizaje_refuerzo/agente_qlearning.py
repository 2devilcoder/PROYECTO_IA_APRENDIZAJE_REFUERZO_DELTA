"""Agente Q-Learning tabular para el entorno discreto del robot Delta.

Este módulo aprende a reorganizar tres peones (dos blancos y uno rojo)
utilizando una posición VACIO como espacio auxiliar. No controla el robot,
no utiliza la cámara y no abre conexiones seriales.

Ejecución desde la carpeta raíz del proyecto:
    python aprendizaje_refuerzo\\agente_qlearning.py
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # Permite importar como paquete o ejecutar este archivo directamente.
    from .entorno_delta import Accion, EntornoDelta, Estado
except ImportError:
    from entorno_delta import Accion, EntornoDelta, Estado


# ============================================================
# CONFIGURACIÓN DEL ENTRENAMIENTO
# ============================================================

SEMILLA = 42
EPISODIOS = 15_000
MAX_PASOS_POR_EPISODIO = 30

TASA_APRENDIZAJE = 0.15       # alpha
FACTOR_DESCUENTO = 0.95       # gamma
EPSILON_INICIAL = 1.0
EPSILON_MINIMO = 0.03
DECAY_EPSILON = 0.9995

RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
CARPETA_RESULTADOS = RAIZ_PROYECTO / "resultados"
ARCHIVO_MODELO = CARPETA_RESULTADOS / "q_table_delta.npz"
ARCHIVO_HISTORIAL = CARPETA_RESULTADOS / "historial_qlearning.csv"


class AgenteQLearning:
    """Aprende valores Q(s, a) para los estados y acciones del EntornoDelta."""

    def __init__(
        self,
        entorno: EntornoDelta,
        alpha: float = TASA_APRENDIZAJE,
        gamma: float = FACTOR_DESCUENTO,
        epsilon_inicial: float = EPSILON_INICIAL,
        epsilon_minimo: float = EPSILON_MINIMO,
        decay_epsilon: float = DECAY_EPSILON,
        seed: int = SEMILLA,
    ) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha debe estar en el intervalo (0, 1].")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma debe estar en el intervalo [0, 1].")
        if not 0.0 <= epsilon_minimo <= epsilon_inicial <= 1.0:
            raise ValueError("Los valores de epsilon no son válidos.")
        if not 0.0 < decay_epsilon <= 1.0:
            raise ValueError("decay_epsilon debe estar en el intervalo (0, 1].")

        self.entorno = entorno
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_inicial = epsilon_inicial
        self.epsilon_minimo = epsilon_minimo
        self.decay_epsilon = decay_epsilon
        self.rng = random.Random(seed)

        # Una fila por estado y una columna por acción global.
        self.q_table = np.zeros(
            (len(entorno.states), len(entorno.actions)),
            dtype=np.float64,
        )

    def epsilon_en_episodio(self, episodio: int) -> float:
        """Reduce gradualmente la exploración durante el entrenamiento."""
        return max(
            self.epsilon_minimo,
            self.epsilon_inicial * (self.decay_epsilon ** episodio),
        )

    def seleccionar_accion(
        self,
        estado: Estado,
        epsilon: float = 0.0,
    ) -> Accion:
        """Selecciona una acción legal con política epsilon-greedy."""
        acciones_legales = self.entorno.get_legal_actions(estado)
        if not acciones_legales:
            raise RuntimeError("El estado no tiene acciones legales disponibles.")

        # Exploración: elegir al azar entre acciones legales.
        if self.rng.random() < epsilon:
            return self.rng.choice(acciones_legales)

        # Explotación: elegir la acción con mayor Q entre las legales.
        indice_estado = self.entorno.state_index(estado)
        indices_legales = [
            self.entorno.action_index(action) for action in acciones_legales
        ]
        valores = self.q_table[indice_estado, indices_legales]
        valor_maximo = float(np.max(valores))

        # Desempate aleatorio para no favorecer siempre la primera acción.
        mejores = [
            acciones_legales[i]
            for i, valor in enumerate(valores)
            if np.isclose(float(valor), valor_maximo)
        ]
        return self.rng.choice(mejores)

    def entrenar(
        self,
        episodios: int = EPISODIOS,
        max_pasos: int = MAX_PASOS_POR_EPISODIO,
        mostrar_cada: int = 1000,
    ) -> List[dict]:
        """Entrena Q-Learning con estados iniciales válidos aleatorios."""
        if episodios <= 0 or max_pasos <= 0:
            raise ValueError("episodios y max_pasos deben ser mayores que cero.")

        historial: List[dict] = []
        exitos_acumulados = 0

        print("\n==============================================")
        print(" ENTRENAMIENTO DEL AGENTE Q-LEARNING")
        print("==============================================")
        print(f"Episodios: {episodios}")
        print(f"Estados: {len(self.entorno.states)}")
        print(f"Acciones definidas: {len(self.entorno.actions)}")
        print(f"Tasa de aprendizaje (alpha): {self.alpha}")
        print(f"Factor de descuento (gamma): {self.gamma}")
        print(
            f"Exploración (epsilon): {self.epsilon_inicial} -> "
            f"{self.epsilon_minimo}"
        )
        print("----------------------------------------------")

        for episodio in range(1, episodios + 1):
            estado = self.entorno.reset(exclude_goal=True)
            epsilon = self.epsilon_en_episodio(episodio - 1)
            recompensa_total = 0.0
            pasos_realizados = 0
            exito = False

            for _ in range(max_pasos):
                accion = self.seleccionar_accion(estado, epsilon)
                siguiente_estado, recompensa, terminado, _info = (
                    self.entorno.step(accion)
                )

                indice_estado = self.entorno.state_index(estado)
                indice_accion = self.entorno.action_index(accion)

                if terminado:
                    objetivo_q = recompensa
                    exito = True
                else:
                    acciones_siguientes = self.entorno.get_legal_actions(
                        siguiente_estado
                    )
                    indice_siguiente = self.entorno.state_index(siguiente_estado)
                    indices_siguientes = [
                        self.entorno.action_index(a) for a in acciones_siguientes
                    ]
                    mejor_q_siguiente = float(
                        np.max(self.q_table[indice_siguiente, indices_siguientes])
                    )
                    objetivo_q = recompensa + self.gamma * mejor_q_siguiente

                valor_actual = self.q_table[indice_estado, indice_accion]
                self.q_table[indice_estado, indice_accion] = (
                    valor_actual + self.alpha * (objetivo_q - valor_actual)
                )

                estado = siguiente_estado
                recompensa_total += recompensa
                pasos_realizados += 1

                if terminado:
                    break

            if exito:
                exitos_acumulados += 1

            historial.append(
                {
                    "episodio": episodio,
                    "recompensa_total": recompensa_total,
                    "pasos": pasos_realizados,
                    "exito": int(exito),
                    "epsilon": epsilon,
                }
            )

            if mostrar_cada > 0 and (
                episodio % mostrar_cada == 0 or episodio == episodios
            ):
                porcentaje = exitos_acumulados / episodio * 100.0
                print(
                    f"Episodio {episodio:>6}/{episodios} | "
                    f"Éxito acumulado: {porcentaje:6.2f}% | "
                    f"Epsilon: {epsilon:.4f}"
                )

        print("----------------------------------------------")
        print("Entrenamiento finalizado.")
        return historial

    def resolver(
        self,
        estado_inicial: Sequence[str],
        max_pasos: int = 30,
    ) -> dict:
        """Aplica la política aprendida a un estado inicial sin explorar."""
        estado = self.entorno.validate_inventory(estado_inicial)
        self.entorno.reset(initial_state=estado)

        trayectoria = [estado]
        acciones_realizadas: List[Accion] = []
        estados_visitados = {estado}
        exito = estado == self.entorno.target_state

        for _ in range(max_pasos):
            if exito:
                break

            accion = self.seleccionar_accion(estado, epsilon=0.0)
            siguiente_estado, _recompensa, terminado, _info = (
                self.entorno.step(accion)
            )

            acciones_realizadas.append(accion)
            trayectoria.append(siguiente_estado)
            estado = siguiente_estado
            exito = terminado

            # Evita que una política incompleta quede atrapada en un ciclo.
            if not exito and estado in estados_visitados:
                break
            estados_visitados.add(estado)

        return {
            "estado_inicial": tuple(estado_inicial),
            "trayectoria": trayectoria,
            "acciones": acciones_realizadas,
            "exito": exito,
            "pasos": len(acciones_realizadas),
        }

    def evaluar_todos_los_estados(self) -> List[dict]:
        """Evalúa la política aprendida desde cada estado no objetivo."""
        resultados = []
        for estado_inicial in self.entorno.states:
            if estado_inicial == self.entorno.target_state:
                continue

            resultado = self.resolver(estado_inicial)
            resultado["optimo"] = self.entorno.shortest_path_length(
                estado_inicial
            )
            resultado["solucion_optima"] = (
                resultado["exito"]
                and resultado["pasos"] == resultado["optimo"]
            )
            resultados.append(resultado)
        return resultados

    def guardar(self) -> None:
        """Guarda la tabla Q y la definición de estados/acciones."""
        CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            ARCHIVO_MODELO,
            q_table=self.q_table,
            states=np.asarray(self.entorno.states, dtype="U8"),
            actions=np.asarray(self.entorno.actions, dtype=np.int64),
            target_state=np.asarray(self.entorno.target_state, dtype="U8"),
            alpha=np.asarray(self.alpha),
            gamma=np.asarray(self.gamma),
        )
        print(f"Tabla Q guardada en: {ARCHIVO_MODELO}")

    @staticmethod
    def guardar_historial(historial: List[dict]) -> None:
        """Guarda las métricas de cada episodio en CSV."""
        CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
        if not historial:
            return
        with open(ARCHIVO_HISTORIAL, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(historial[0].keys()))
            writer.writeheader()
            writer.writerows(historial)
        print(f"Historial guardado en: {ARCHIVO_HISTORIAL}")


def imprimir_evaluacion(resultados: List[dict]) -> None:
    """Muestra los resultados de la política para los 11 estados iniciales."""
    exitos = sum(resultado["exito"] for resultado in resultados)
    optimos = sum(resultado["solucion_optima"] for resultado in resultados)

    print("\n==============================================")
    print(" EVALUACIÓN DE LA POLÍTICA APRENDIDA")
    print("==============================================")
    print("Estado objetivo:")
    print(" ", EntornoDelta.format_state(EntornoDelta().target_state))
    print("\nResultados por configuración inicial:")

    for numero, resultado in enumerate(resultados, start=1):
        estado_texto = EntornoDelta.format_state(resultado["estado_inicial"])
        estado_texto = estado_texto.replace(" | ", " / ")
        estado_texto = estado_texto.replace("=", ":")
        estado = "ÉXITO" if resultado["exito"] else "NO RESUELTO"
        print(
            f"{numero:02d}. {estado} | "
            f"{resultado['pasos']} paso(s) | "
            f"óptimo: {resultado['optimo']} | {estado_texto}"
        )

    print("\nResumen:")
    print(f"Configuraciones resueltas: {exitos}/{len(resultados)}")
    print(f"Soluciones con longitud óptima: {optimos}/{len(resultados)}")
    if resultados:
        print(f"Tasa de éxito: {exitos / len(resultados) * 100:.2f}%")
        print(f"Tasa de optimalidad: {optimos / len(resultados) * 100:.2f}%")


def main() -> int:
    print("\n==============================================")
    print(" PROYECTO IA - ROBOT DELTA")
    print(" APRENDIZAJE POR REFUERZO: Q-LEARNING")
    print("==============================================")
    print("Cámara: NO se abre")
    print("Arduino/Bluetooth: NO se conecta")
    print("Movimiento físico: NO")

    entorno = EntornoDelta(seed=SEMILLA)
    agente = AgenteQLearning(entorno, seed=SEMILLA)

    historial = agente.entrenar()
    agente.guardar_historial(historial)
    agente.guardar()

    resultados = agente.evaluar_todos_los_estados()
    imprimir_evaluacion(resultados)

    print("\nSimulación finalizada. El robot físico no fue conectado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
