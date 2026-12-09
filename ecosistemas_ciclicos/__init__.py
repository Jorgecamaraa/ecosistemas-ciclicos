"""Ecosistemas cíclicos 2D: teoría de juegos evolutivos y mecánica estadística."""

from ecosistemas_ciclicos.juegos import (
    NOMBRES_RPS,
    NOMBRES_RPSLS,
    calcular_equilibrio_nash,
    equilibrio_nash_rps_cerrado,
    matriz_rps,
    matriz_rpsls,
    probabilidad_boltzmann,
    simular_replicador_ode,
)
from ecosistemas_ciclicos.metricas import (
    densidad_fronteras,
    entropia_biodiversidad,
    especies_vivas,
    proporciones_estrategias,
)
from ecosistemas_ciclicos.motor import EcosistemaCiclico
from ecosistemas_ciclicos.visualizacion import (
    COLOR_VACIO_HEX,
    COLORES_ESTRATEGIAS_HEX,
    colores_estrategias,
    guardar_gif_simulacion,
    tablero_a_rgb,
)

__version__ = "0.1.0"

__all__ = [
    "COLOR_VACIO_HEX",
    "COLORES_ESTRATEGIAS_HEX",
    "EcosistemaCiclico",
    "NOMBRES_RPS",
    "NOMBRES_RPSLS",
    "calcular_equilibrio_nash",
    "colores_estrategias",
    "densidad_fronteras",
    "entropia_biodiversidad",
    "equilibrio_nash_rps_cerrado",
    "especies_vivas",
    "guardar_gif_simulacion",
    "matriz_rps",
    "matriz_rpsls",
    "probabilidad_boltzmann",
    "proporciones_estrategias",
    "simular_replicador_ode",
    "tablero_a_rgb",
]
