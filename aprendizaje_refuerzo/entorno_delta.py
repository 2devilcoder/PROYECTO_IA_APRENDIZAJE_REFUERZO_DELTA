"""Entorno discreto para aprender a organizar peones en una base Delta.

Primera versión: cuatro posiciones, tres peones y una posición vacía
que funciona como espacio auxiliar. El agente mueve un peón desde una
posición ocupada hacia la única posición vacía.

Este módulo NO controla el robot ni abre conexiones seriales.
"""

from __future__ import annotations

from collections import Counter, deque
from itertools import permutations
import random
from typing import Dict, Iterable, List, Optional, Tuple


POSICIONES = ("P1", "P2", "P3", "P4")
CLASES_VALIDAS = frozenset({"ROJO", "BLANCO", "VACIO"})

# Objetivo inicial acordado como ejemplo:
# P1 = BLANCO, P2 = ROJO, P3 = BLANCO, P4 = VACIO.
OBJETIVO_INICIAL = ("BLANCO", "ROJO", "BLANCO", "VACIO")

Estado = Tuple[str, str, str, str]
Accion = Tuple[int, int]  # (indice_origen, indice_destino), índices 0..3


class EntornoDelta:
    """Simula la reorganización de peones en cuatro posiciones fijas.

    Reglas de esta primera versión:
    - Hay exactamente tres peones y una posición VACIO.
    - Los colores y la cantidad de peones se conservan en cada movimiento.
    - Una acción mueve un peón desde una posición ocupada hasta VACIO.
    - No se permite mover hacia una posición ocupada ni desde VACIO.
    - El episodio termina al alcanzar exactamente el estado objetivo.
    """

    def __init__(
        self,
        target_state: Iterable[str] = OBJETIVO_INICIAL,
        seed: Optional[int] = None,
    ) -> None:
        self.target_state: Estado = self._validate_state(target_state)
        if self.target_state.count("VACIO") != 1:
            raise ValueError(
                "Esta primera versión necesita exactamente una posición VACIO "
                "para utilizarla como espacio auxiliar."
            )

        self.inventory = Counter(self.target_state)
        self.states: List[Estado] = sorted(set(permutations(self.target_state, 4)))
        self.state_to_index: Dict[Estado, int] = {
            state: index for index, state in enumerate(self.states)
        }

        self.actions: List[Accion] = [
            (source, destination)
            for source in range(4)
            for destination in range(4)
            if source != destination
        ]
        self.action_to_index: Dict[Accion, int] = {
            action: index for index, action in enumerate(self.actions)
        }

        self.rng = random.Random(seed)
        self.state: Estado = self.target_state
        self.done = True

    @staticmethod
    def _validate_state(values: Iterable[str]) -> Estado:
        state = tuple(str(value).strip().upper() for value in values)
        if len(state) != 4:
            raise ValueError("Un estado debe contener exactamente P1, P2, P3 y P4.")
        unknown = set(state) - CLASES_VALIDAS
        if unknown:
            raise ValueError(f"Clases no reconocidas: {sorted(unknown)}")
        return state  # type: ignore[return-value]

    def validate_inventory(self, state: Iterable[str]) -> Estado:
        """Valida que un estado conserve las piezas del objetivo."""
        checked = self._validate_state(state)
        if Counter(checked) != self.inventory:
            raise ValueError(
                "La configuración inicial no tiene la misma cantidad de "
                "peones rojos, blancos y espacios vacíos que el objetivo."
            )
        return checked

    def reset(
        self,
        initial_state: Optional[Iterable[str]] = None,
        exclude_goal: bool = False,
    ) -> Estado:
        """Inicia un episodio en un estado indicado o aleatorio válido."""
        if initial_state is not None:
            new_state = self.validate_inventory(initial_state)
        else:
            candidates = self.states
            if exclude_goal:
                candidates = [state for state in self.states if state != self.target_state]
            new_state = self.rng.choice(candidates)

        self.state = new_state
        self.done = self.state == self.target_state
        return self.state

    def get_legal_actions(self, state: Optional[Iterable[str]] = None) -> List[Accion]:
        """Devuelve acciones (origen, destino) válidas en el estado indicado."""
        current = self.state if state is None else self.validate_inventory(state)
        empty_index = current.index("VACIO")
        return [
            (source, empty_index)
            for source, piece in enumerate(current)
            if piece != "VACIO"
        ]

    def state_index(self, state: Optional[Iterable[str]] = None) -> int:
        current = self.state if state is None else self.validate_inventory(state)
        return self.state_to_index[current]

    def action_index(self, action: Accion) -> int:
        try:
            return self.action_to_index[action]
        except KeyError as exc:
            raise ValueError(f"Acción desconocida: {action}") from exc

    def describe_action(self, action: Accion) -> str:
        source, destination = action
        if not (0 <= source < 4 and 0 <= destination < 4):
            raise ValueError(f"Índices de acción fuera de rango: {action}")
        return f"MOVER({POSICIONES[source]} -> {POSICIONES[destination]})"

    @staticmethod
    def format_state(state: Iterable[str]) -> str:
        checked = EntornoDelta._validate_state(state)
        return " | ".join(
            f"{POSICIONES[index]}={piece}" for index, piece in enumerate(checked)
        )

    def step(self, action: Accion) -> Tuple[Estado, float, bool, dict]:
        """Ejecuta una acción válida y devuelve (estado, recompensa, fin, info)."""
        if self.done:
            raise RuntimeError("El episodio terminó. Llama a reset() antes de mover.")

        if action not in self.action_to_index:
            raise ValueError(f"Acción desconocida: {action}")

        legal_actions = self.get_legal_actions()
        if action not in legal_actions:
            raise ValueError(
                f"Movimiento ilegal {self.describe_action(action)}. "
                "El origen debe estar ocupado y el destino debe estar VACIO."
            )

        source, destination = action
        next_values = list(self.state)
        next_values[destination] = next_values[source]
        next_values[source] = "VACIO"
        self.state = self._validate_state(next_values)

        self.done = self.state == self.target_state
        reward = 100.0 if self.done else -1.0

        info = {
            "action_name": self.describe_action(action),
            "reached_goal": self.done,
            "empty_position": POSICIONES[self.state.index("VACIO")],
        }
        return self.state, reward, self.done, info

    def shortest_path_length(self, initial_state: Iterable[str]) -> Optional[int]:
        """Calcula por búsqueda en anchura la distancia óptima al objetivo.

        Se usa para validar el simulador y, posteriormente, comparar Q-Learning
        contra una solución óptima de referencia. No entrena al agente.
        """
        start = self.validate_inventory(initial_state)
        if start == self.target_state:
            return 0

        queue = deque([(start, 0)])
        visited = {start}
        while queue:
            state, distance = queue.popleft()
            empty_index = state.index("VACIO")
            for source, piece in enumerate(state):
                if piece == "VACIO":
                    continue
                next_values = list(state)
                next_values[empty_index] = piece
                next_values[source] = "VACIO"
                next_state = self._validate_state(next_values)
                if next_state == self.target_state:
                    return distance + 1
                if next_state not in visited:
                    visited.add(next_state)
                    queue.append((next_state, distance + 1))
        return None


if __name__ == "__main__":
    env = EntornoDelta(seed=42)
    print("=" * 54)
    print("ENTORNO DELTA - SIMULACIÓN INICIAL")
    print("=" * 54)
    print("Objetivo:", env.format_state(env.target_state))
    print("Estados posibles con el inventario objetivo:", len(env.states))
    print("Acciones origen-destino definidas:", len(env.actions))
    print("\nEjemplo de estado inicial:")
    initial = env.reset(exclude_goal=True)
    print(env.format_state(initial))
    print("Acciones válidas:")
    for action in env.get_legal_actions():
        print(" -", env.describe_action(action))
    print("\nDistancia óptima de este ejemplo:", env.shortest_path_length(initial))
    print("\nEntorno preparado. No se ha conectado ni movido el robot.")
