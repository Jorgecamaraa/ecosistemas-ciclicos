"""Matrices de pagos cíclicas, equilibrio de Nash, regla de Boltzmann y replicador."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linprog

NOMBRES_RPS: tuple[str, ...] = ("Piedra", "Papel", "Tijera")
NOMBRES_RPSLS: tuple[str, ...] = ("Piedra", "Papel", "Tijera", "Lagarto", "Spock")


def _validar_pesos(pesos: Sequence[float], esperado: int) -> np.ndarray:
    arr = np.asarray(pesos, dtype=float)
    if arr.ndim != 1 or arr.size != esperado:
        raise ValueError(f"Se esperaban exactamente {esperado} pesos, se recibieron {arr.size}.")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("Todos los pesos de ataque deben ser finitos y estrictamente positivos.")
    return arr


def _construir_matriz_torneo(
    n_estrategias: int,
    victorias: Sequence[tuple[int, int]],
    pesos: np.ndarray,
) -> np.ndarray:
    matriz = np.zeros((n_estrategias, n_estrategias), dtype=float)
    for ganador, perdedor in victorias:
        fuerza = float(pesos[ganador])
        matriz[ganador, perdedor] = fuerza
        matriz[perdedor, ganador] = -fuerza
    return matriz


def matriz_rps(pesos: Sequence[float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """Construye la matriz antisimétrica 3x3 de Piedra-Papel-Tijera.

    Orden de estrategias: 0=Piedra, 1=Papel, 2=Tijera.
    Victorias: Piedra -> Tijera, Papel -> Piedra, Tijera -> Papel.
    """
    w = _validar_pesos(pesos, 3)
    victorias = ((0, 2), (1, 0), (2, 1))
    return _construir_matriz_torneo(3, victorias, w)


def matriz_rpsls(pesos: Sequence[float] = (1.0, 1.0, 1.0, 1.0, 1.0)) -> np.ndarray:
    """Construye la matriz antisimétrica 5x5 de Piedra-Papel-Tijera-Lagarto-Spock.

    Orden de estrategias: 0=Piedra, 1=Papel, 2=Tijera, 3=Lagarto, 4=Spock.
    Cada estrategia vence exactamente a dos y pierde contra dos.
    """
    w = _validar_pesos(pesos, 5)
    victorias = (
        (0, 2),  # Piedra aplasta Tijera
        (0, 3),  # Piedra aplasta Lagarto
        (1, 0),  # Papel envuelve Piedra
        (1, 4),  # Papel desautoriza Spock
        (2, 1),  # Tijera corta Papel
        (2, 3),  # Tijera decapita Lagarto
        (3, 1),  # Lagarto devora Papel
        (3, 4),  # Lagarto envenena Spock
        (4, 0),  # Spock vaporiza Piedra
        (4, 2),  # Spock rompe Tijera
    )
    return _construir_matriz_torneo(5, victorias, w)


def equilibrio_nash_rps_cerrado(pesos: Sequence[float]) -> np.ndarray:
    """Calcula el equilibrio de Nash exacto en forma cerrada para RPS asimétrico.

    Para A con pesos w = (w_R, w_P, w_S), el núcleo de A cumple A x* = 0 con:
        x* = (w_S, w_R, w_P) / (w_R + w_P + w_S).

    Nótese la paradoja del más fuerte: aumentar la fuerza de ataque de Piedra (w_R)
    no aumenta la proporción de equilibrio de Piedra, sino la de su depredador Papel (x_P*).
    """
    w_r, w_p, w_s = _validar_pesos(pesos, 3)
    total = w_r + w_p + w_s
    return np.array([w_s / total, w_r / total, w_p / total], dtype=float)


def calcular_equilibrio_nash(matriz_pagos: np.ndarray) -> tuple[np.ndarray, float]:
    """Resuelve el equilibrio minimax (Nash) de un juego matricial de suma cero vía LP.

    Maximiza el pago garantizado v del jugador fila sujeto a:
        A^T x >= v * 1   <=>   -A^T x + v * 1 <= 0
        sum(x) = 1, x >= 0.
    """
    a = np.asarray(matriz_pagos, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 2:
        raise ValueError("La matriz de pagos debe ser cuadrada con dimensión al menos 2x2.")

    k = a.shape[0]
    # Variables z = [x_0, ..., x_{k-1}, v]
    c = np.zeros(k + 1, dtype=float)
    c[-1] = -1.0  # minimizar -v equivale a maximizar v

    a_ub = np.hstack([-a.T, np.ones((k, 1), dtype=float)])
    b_ub = np.zeros(k, dtype=float)

    a_eq = np.zeros((1, k + 1), dtype=float)
    a_eq[0, :k] = 1.0
    b_eq = np.array([1.0], dtype=float)

    bounds = [(0.0, 1.0)] * k + [(None, None)]

    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        raise RuntimeError(f"No se pudo resolver el equilibrio de Nash por programación lineal: {res.message}")

    estrategia = np.clip(res.x[:k], 0.0, 1.0)
    estrategia /= estrategia.sum()
    valor_juego = float(res.x[-1])
    return estrategia, valor_juego


def probabilidad_boltzmann(
    delta_u: np.ndarray | float,
    temperatura: float,
) -> np.ndarray | float:
    """Calcula la probabilidad de transición de Fermi-Boltzmann P = 1 / (1 + exp(-delta_u / T)).

    Cuando temperatura == 0 se aplica el límite determinista (1 si delta_u > 0, 0 si < 0, 0.5 si == 0).
    """
    if temperatura < 0.0 or not np.isfinite(temperatura):
        raise ValueError("La temperatura debe ser un número finito >= 0.")

    es_escalar = np.ndim(delta_u) == 0
    arr = np.asarray(delta_u, dtype=float)

    if temperatura == 0.0:
        prob = np.where(arr > 0.0, 1.0, np.where(arr < 0.0, 0.0, 0.5))
    else:
        t_eff = max(float(temperatura), 1e-9)
        exponente = np.clip(-arr / t_eff, -50.0, 50.0)
        prob = 1.0 / (1.0 + np.exp(exponente))

    if es_escalar:
        return float(prob)
    return prob


def simular_replicador_ode(
    matriz_pagos: np.ndarray,
    x0: Sequence[float],
    t_max: float = 40.0,
    n_puntos: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Integra la dinámica del replicador de campo medio dx_i/dt = x_i * ((Ax)_i - x^T A x)."""
    a = np.asarray(matriz_pagos, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("La matriz de pagos debe ser cuadrada.")

    inicial = np.asarray(x0, dtype=float)
    if inicial.ndim != 1 or inicial.size != a.shape[0]:
        raise ValueError("La condición inicial x0 debe coincidir con la dimensión de matriz_pagos.")
    if np.any(inicial < 0.0) or inicial.sum() <= 0.0:
        raise ValueError("x0 debe ser no negativo y con suma positiva.")
    inicial = inicial / inicial.sum()

    def rhs(_t: float, x: np.ndarray) -> np.ndarray:
        pagos = a @ x
        pago_medio = float(x @ pagos)
        return x * (pagos - pago_medio)

    t_eval = np.linspace(0.0, float(t_max), int(n_puntos))
    sol = solve_ivp(rhs, (0.0, float(t_max)), inicial, t_eval=t_eval, method="RK45", rtol=1e-7, atol=1e-9)
    if not sol.success:
        raise RuntimeError(f"Error al integrar la ODE del replicador: {sol.message}")

    return sol.t, sol.y.T
