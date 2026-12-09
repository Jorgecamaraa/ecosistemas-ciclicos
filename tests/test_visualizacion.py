"""Pruebas unitarias para renderizado RGB, exportación de GIFs y gráficas."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from PIL import Image

from ecosistemas_ciclicos.juegos import calcular_equilibrio_nash, matriz_rps, matriz_rpsls
from ecosistemas_ciclicos.motor import EcosistemaCiclico
from ecosistemas_ciclicos.visualizacion import (
    graficar_paradoja_mas_fuerte,
    guardar_gif_simulacion,
    tablero_a_rgb,
)


class TestVisualizacion(unittest.TestCase):
    def test_tablero_a_rgb_dimensiones_y_tipo(self) -> None:
        eco = EcosistemaCiclico(matriz_rpsls(), lado=30, semilla=5)
        rgb = tablero_a_rgb(eco.tablero, escala=3)
        self.assertEqual(rgb.shape, (90, 90, 3))
        self.assertEqual(rgb.dtype.name, "uint8")

    def test_guardar_gif_simulacion_crea_cuadros_validos(self) -> None:
        eco = EcosistemaCiclico(matriz_rps(), lado=32, movilidad=0.6, temperatura=0.25, semilla=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            ruta = Path(tmpdir) / "prueba.gif"
            salida = guardar_gif_simulacion(
                eco,
                ruta,
                n_frames=6,
                barridos_por_frame=3,
                barridos_calentamiento=5,
                escala=2,
                fps=10,
            )
            self.assertTrue(salida.exists())
            self.assertGreater(salida.stat().st_size, 500)
            with Image.open(salida) as img:
                self.assertEqual(img.size, (64, 64))
                self.assertEqual(getattr(img, "n_frames", 1), 6)

    def test_graficar_paradoja_genera_png(self) -> None:
        pesos_m = (2.5, 0.8, 1.5)
        pesos_e = (4.0, 0.5, 2.0)
        a_m = matriz_rps(pesos_m)
        a_e = matriz_rps(pesos_e)
        nash_m, _ = calcular_equilibrio_nash(a_m)
        nash_e, _ = calcular_equilibrio_nash(a_e)

        eco_m = EcosistemaCiclico(a_m, lado=30, movilidad=0.4, temperatura=0.2, semilla=1)
        eco_e = EcosistemaCiclico(a_e, lado=30, movilidad=0.4, temperatura=0.2, semilla=2)
        hist_m = eco_m.ejecutar(20, cada=5)
        hist_e = eco_e.ejecutar(20, cada=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            ruta = Path(tmpdir) / "paradoja.png"
            salida = graficar_paradoja_mas_fuerte(
                eco_m.tablero,
                hist_m,
                nash_m,
                pesos_m,
                eco_e.tablero,
                hist_e,
                nash_e,
                pesos_e,
                eco_m.nombres,
                ruta,
            )
            self.assertTrue(salida.exists())
            self.assertGreater(salida.stat().st_size, 10000)


if __name__ == "__main__":
    unittest.main()
