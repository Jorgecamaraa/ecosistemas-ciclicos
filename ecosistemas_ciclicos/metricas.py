"""Métricas poblacionales, de biodiversidad y espaciales para ecosistemas cíclicos."""

from __future__ import annotations

import numpy as np


def proporciones_estrategias(tablero: np.ndarray, n_estrategias: int) -> np.ndarray:
    """Calcula la fracción de cada estrategia sobre las celdas ocupadas (estado >= 0).

    Si no hay celdas ocupadas, devuelve un vector de ceros de longitud n_estrategias.
    """
    if n_estrategias < 1:
        raise ValueError("n_estrategias debe ser al menos 1.")

    ocupadas = tablero[tablero >= 0]
    total = ocupadas.size
    if total == 0:
        return np.zeros(n_estrategias, dtype=float)

    conteos = np.bincount(ocupadas.astype(np.int64), minlength=n_estrategias)[:n_estrategias]
    return conteos.astype(float) / float(total)


def entropia_biodiversidad(proporciones: np.ndarray) -> float:
    """Entropía de Shannon normalizada en [0, 1]: -sum(p * log(p)) / log(K).

    Vale 1.0 cuando todas las K estrategias coexisten en igual proporción y 0.0
    cuando una sola estrategia domina el 100 % (o si no quedan especies vivas).
    """
    p = np.asarray(proporciones, dtype=float)
    k = p.size
    if k <= 1:
        return 0.0

    positivas = p[p > 0.0]
    if positivas.size <= 1:
        return 0.0

    positivas = positivas / positivas.sum()
    entropia = -float(np.sum(positivas * np.log(positivas)))
    normalizada = entropia / float(np.log(k))
    return float(np.clip(normalizada, 0.0, 1.0))


def especies_vivas(proporciones: np.ndarray, umbral: float = 1e-3) -> int:
    """Cuenta cuántas estrategias mantienen una proporción estrictamente mayor al umbral."""
    p = np.asarray(proporciones, dtype=float)
    return int(np.sum(p > float(umbral)))


def densidad_fronteras(tablero: np.ndarray) -> float:
    """Fracción de enlaces vecinos (horizontales y verticales periódicos) entre estados distintos."""
    arr = np.asarray(tablero)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("El tablero debe ser un arreglo 2D no vacío.")

    diff_vertical = (arr != np.roll(arr, -1, axis=0)).mean()
    diff_horizontal = (arr != np.roll(arr, -1, axis=1)).mean()
    return float(0.5 * (diff_vertical + diff_horizontal))
