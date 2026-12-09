"""Motor de simulación 2D vectorizado con partición periódica en pares disjuntos."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from ecosistemas_ciclicos.juegos import NOMBRES_RPS, NOMBRES_RPSLS, probabilidad_boltzmann
from ecosistemas_ciclicos.metricas import (
    densidad_fronteras,
    entropia_biodiversidad,
    especies_vivas,
    proporciones_estrategias,
)

ModoDinamica = Literal["may_leonard", "vecindad"]


def _construir_subredes(lado: int) -> list[tuple[tuple[object, object], tuple[object, object]]]:
    """Construye particiones de pares de vecinos disjuntos sobre el toro L x L.

    Para L par usa 4 subredes (2 ejes x 2 desplazamientos).
    Para L impar usa 6 subredes (2 ejes x 3 desplazamientos) con n_pares = L // 2,
    garantizando que ningún índice se repita dentro de una misma actualización vectorizada.
    """
    n_pares = lado // 2
    offsets = (0, 1) if lado % 2 == 0 else (0, 1, 2)
    base = 2 * np.arange(n_pares, dtype=np.intp)

    subredes: list[tuple[tuple[object, object], tuple[object, object]]] = []
    for axis in (0, 1):
        for offset in offsets:
            idx1 = (offset + base) % lado
            idx2 = (idx1 + 1) % lado
            if axis == 0:
                s1 = (idx1, slice(None))
                s2 = (idx2, slice(None))
            else:
                s1 = (slice(None), idx1)
                s2 = (slice(None), idx2)
            subredes.append((s1, s2))
    return subredes


class EcosistemaCiclico:
    """Cadena de Markov espacial 2D para juegos evolutivos cíclicos con temperatura T y movilidad m."""

    def __init__(
        self,
        matriz_pagos: np.ndarray,
        lado: int = 160,
        temperatura: float = 0.25,
        movilidad: float = 0.70,
        modo: ModoDinamica = "may_leonard",
        fraccion_vacia_inicial: float = 0.10,
        prob_reproduccion: float = 1.0,
        semilla: int | None = 42,
        nombres: Sequence[str] | None = None,
    ) -> None:
        a = np.asarray(matriz_pagos, dtype=float)
        if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 2:
            raise ValueError("matriz_pagos debe ser cuadrada de tamaño al menos 2x2.")
        if lado < 4:
            raise ValueError("lado debe ser un entero >= 4.")
        if temperatura < 0.0 or not np.isfinite(temperatura):
            raise ValueError("temperatura debe ser un número finito >= 0.")
        if not (0.0 <= movilidad <= 1.0):
            raise ValueError("movilidad debe estar en [0.0, 1.0].")
        if modo not in ("may_leonard", "vecindad"):
            raise ValueError("modo debe ser 'may_leonard' o 'vecindad'.")
        if not (0.0 <= fraccion_vacia_inicial <= 0.9):
            raise ValueError("fraccion_vacia_inicial debe estar en [0.0, 0.9].")
        if not (0.0 <= prob_reproduccion <= 1.0):
            raise ValueError("prob_reproduccion debe estar en [0.0, 1.0].")

        self.matriz_pagos: np.ndarray = a.copy()
        self.n_estrategias: int = int(a.shape[0])
        self._a_max: float = float(np.max(np.abs(self.matriz_pagos)))
        self.lado: int = int(lado)
        self.temperatura: float = float(temperatura)
        self.movilidad: float = float(movilidad)
        self.modo: ModoDinamica = modo
        self.fraccion_vacia_inicial: float = float(fraccion_vacia_inicial)
        self.prob_reproduccion: float = float(prob_reproduccion)
        self.semilla: int | None = semilla

        if nombres is not None:
            if len(nombres) != self.n_estrategias:
                raise ValueError("La cantidad de nombres debe coincidir con el número de estrategias.")
            self.nombres: tuple[str, ...] = tuple(nombres)
        elif self.n_estrategias == 3:
            self.nombres = NOMBRES_RPS
        elif self.n_estrategias == 5:
            self.nombres = NOMBRES_RPSLS
        else:
            self.nombres = tuple(f"E{i}" for i in range(self.n_estrategias))

        self.rng: np.random.Generator = np.random.default_rng(semilla)
        self._subredes = _construir_subredes(self.lado)
        self.barridos_totales: int = 0
        self.tablero: np.ndarray = self._inicializar_tablero()

    def _inicializar_tablero(self) -> np.ndarray:
        k = self.n_estrategias
        if self.modo == "may_leonard":
            estados = np.arange(-1, k, dtype=np.int8)
            p_esp = (1.0 - self.fraccion_vacia_inicial) / float(k)
            probs = np.array([self.fraccion_vacia_inicial] + [p_esp] * k, dtype=float)
            probs /= probs.sum()
            return self.rng.choice(estados, size=(self.lado, self.lado), p=probs).astype(np.int8)

        estados = np.arange(0, k, dtype=np.int8)
        return self.rng.choice(estados, size=(self.lado, self.lado)).astype(np.int8)

    def reiniciar(self, semilla: int | None = None) -> None:
        """Reinicia el tablero con una nueva semilla (o la original si es None)."""
        if semilla is not None:
            self.semilla = semilla
        self.rng = np.random.default_rng(self.semilla)
        self.barridos_totales = 0
        self.tablero = self._inicializar_tablero()

    def _utilidad_vecindad(self) -> np.ndarray:
        g = self.tablero
        a = self.matriz_pagos
        return (
            a[g, np.roll(g, -1, axis=0)]
            + a[g, np.roll(g, 1, axis=0)]
            + a[g, np.roll(g, -1, axis=1)]
            + a[g, np.roll(g, 1, axis=1)]
        )

    def _paso_may_leonard(self, s1: tuple[object, object], s2: tuple[object, object]) -> None:
        a = self.tablero[s1].copy()
        b = self.tablero[s2].copy()
        forma = a.shape

        # 1. Movilidad (intercambio difusivo de vecinos)
        sw = self.rng.random(forma) < self.movilidad
        a_nuevo = np.where(sw, b, a)
        b_nuevo = np.where(sw, a, b)

        act = ~sw
        if not np.any(act):
            self.tablero[s1] = a_nuevo
            self.tablero[s2] = b_nuevo
            return

        # 2. Reproducción en celdas vacías (-1)
        if self.prob_reproduccion > 0.0:
            rep_ab = act & (a >= 0) & (b == -1)
            rep_ba = act & (b >= 0) & (a == -1)
            if self.prob_reproduccion < 1.0:
                u_rep = self.rng.random(forma) < self.prob_reproduccion
                rep_ab &= u_rep
                rep_ba &= u_rep
            b_nuevo = np.where(rep_ab, a, b_nuevo)
            a_nuevo = np.where(rep_ba, b, a_nuevo)

        # 3. Duelo estratégico con regla de Boltzmann
        cand = act & (a >= 0) & (b >= 0) & (a != b)
        if self._a_max > 0.0 and np.any(cand):
            idx_a = np.maximum(a, 0)
            idx_b = np.maximum(b, 0)
            pagos = self.matriz_pagos[idx_a, idx_b]
            prob_encuentro = np.abs(pagos) / self._a_max
            enc = cand & (self.rng.random(forma) < prob_encuentro)
            if np.any(enc):
                p_gana_a = probabilidad_boltzmann(pagos, self.temperatura)
                gana_a = self.rng.random(forma) < p_gana_a
                b_nuevo = np.where(enc & gana_a, -1, b_nuevo)
                a_nuevo = np.where(enc & (~gana_a), -1, a_nuevo)

        self.tablero[s1] = a_nuevo
        self.tablero[s2] = b_nuevo

    def _paso_vecindad(self, s1: tuple[object, object], s2: tuple[object, object]) -> None:
        utilidad = self._utilidad_vecindad()
        a = self.tablero[s1].copy()
        b = self.tablero[s2].copy()
        forma = a.shape

        # 1. Movilidad (intercambio)
        sw = self.rng.random(forma) < self.movilidad
        a_nuevo = np.where(sw, b, a)
        b_nuevo = np.where(sw, a, b)

        # 2. Imitación por utilidad acumulada de 4 vecinos con regla de Fermi-Boltzmann
        cand = (~sw) & (a != b)
        if np.any(cand):
            u_a = utilidad[s1]
            u_b = utilidad[s2]
            dir_ab = self.rng.random(forma) < 0.5
            u_rand = self.rng.random(forma)

            p_b_adopta_a = probabilidad_boltzmann(u_a - u_b, self.temperatura)
            p_a_adopta_b = probabilidad_boltzmann(u_b - u_a, self.temperatura)

            b_adopta = cand & dir_ab & (u_rand < p_b_adopta_a)
            a_adopta = cand & (~dir_ab) & (u_rand < p_a_adopta_b)

            b_nuevo = np.where(b_adopta, a, b_nuevo)
            a_nuevo = np.where(a_adopta, b, a_nuevo)

        self.tablero[s1] = a_nuevo
        self.tablero[s2] = b_nuevo

    def paso(self, barridos: int = 1) -> None:
        """Avanza la simulación el número indicado de barridos Monte Carlo."""
        if barridos < 0:
            raise ValueError("barridos debe ser >= 0.")
        n_subredes = len(self._subredes)
        actualizar = self._paso_may_leonard if self.modo == "may_leonard" else self._paso_vecindad

        for _ in range(int(barridos)):
            orden = self.rng.permutation(n_subredes)
            for idx in orden:
                s1, s2 = self._subredes[int(idx)]
                actualizar(s1, s2)
            self.barridos_totales += 1

    def estado_metricas(self) -> dict[str, object]:
        """Devuelve un resumen con las métricas actuales del ecosistema."""
        props = proporciones_estrategias(self.tablero, self.n_estrategias)
        return {
            "barrido": self.barridos_totales,
            "proporciones": props,
            "fraccion_vacia": float(np.mean(self.tablero == -1)),
            "entropia": entropia_biodiversidad(props),
            "especies_vivas": especies_vivas(props),
            "fronteras_activas": densidad_fronteras(self.tablero),
        }

    def ejecutar(self, barridos: int, cada: int = 5) -> dict[str, np.ndarray]:
        """Corre la simulación registrando series de tiempo cada cierto número de barridos."""
        if barridos < 0:
            raise ValueError("barridos debe ser >= 0.")
        if cada < 1:
            raise ValueError("cada debe ser >= 1.")

        barridos_hist: list[int] = []
        props_hist: list[np.ndarray] = []
        vacia_hist: list[float] = []
        entropia_hist: list[float] = []
        fronteras_hist: list[float] = []

        def registrar() -> None:
            m = self.estado_metricas()
            barridos_hist.append(int(m["barrido"]))
            props_hist.append(np.asarray(m["proporciones"], dtype=float))
            vacia_hist.append(float(m["fraccion_vacia"]))
            entropia_hist.append(float(m["entropia"]))
            fronteras_hist.append(float(m["fronteras_activas"]))

        registrar()
        restantes = int(barridos)
        while restantes > 0:
            salto = min(int(cada), restantes)
            self.paso(salto)
            restantes -= salto
            registrar()

        return {
            "barrido": np.asarray(barridos_hist, dtype=int),
            "proporciones": np.vstack(props_hist),
            "fraccion_vacia": np.asarray(vacia_hist, dtype=float),
            "entropia": np.asarray(entropia_hist, dtype=float),
            "fronteras_activas": np.asarray(fronteras_hist, dtype=float),
        }
