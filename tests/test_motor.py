"""Pruebas unitarias para el motor espacial 2D y las métricas de biodiversidad."""

from __future__ import annotations

import unittest

import numpy as np

from ecosistemas_ciclicos.juegos import matriz_rps, matriz_rpsls
from ecosistemas_ciclicos.metricas import (
    densidad_fronteras,
    entropia_biodiversidad,
    especies_vivas,
    proporciones_estrategias,
)
from ecosistemas_ciclicos.motor import EcosistemaCiclico


class TestMotorYMetricas(unittest.TestCase):
    def test_reproducibilidad_con_semilla(self) -> None:
        a = matriz_rps()
        eco1 = EcosistemaCiclico(a, lado=40, temperatura=0.25, movilidad=0.65, semilla=123)
        eco2 = EcosistemaCiclico(a, lado=40, temperatura=0.25, movilidad=0.65, semilla=123)
        eco1.paso(25)
        eco2.paso(25)
        self.assertTrue(np.array_equal(eco1.tablero, eco2.tablero))
        self.assertEqual(eco1.barridos_totales, 25)

    def test_conservacion_exacta_por_movilidad_pura_par_e_impar(self) -> None:
        a = matriz_rps()
        for modo in ("may_leonard", "vecindad"):
            for lado in (40, 41):
                eco = EcosistemaCiclico(
                    a,
                    lado=lado,
                    temperatura=0.2,
                    movilidad=1.0,
                    modo=modo,
                    semilla=77,
                )
                estados_iniciales, conteos_iniciales = np.unique(eco.tablero, return_counts=True)
                eco.paso(30)
                estados_finales, conteos_finales = np.unique(eco.tablero, return_counts=True)
                self.assertTrue(np.array_equal(estados_iniciales, estados_finales))
                self.assertTrue(np.array_equal(conteos_iniciales, conteos_finales))

    def test_modos_y_dimensiones_3_y_5_especies(self) -> None:
        for matriz, k in ((matriz_rps(), 3), (matriz_rpsls(), 5)):
            for modo in ("may_leonard", "vecindad"):
                eco = EcosistemaCiclico(
                    matriz,
                    lado=44,
                    temperatura=0.3,
                    movilidad=0.5,
                    modo=modo,
                    semilla=19,
                )
                hist = eco.ejecutar(barridos=30, cada=10)
                self.assertEqual(hist["barrido"].tolist(), [0, 10, 20, 30])
                self.assertEqual(hist["proporciones"].shape, (4, k))

                min_val = -1 if modo == "may_leonard" else 0
                self.assertGreaterEqual(int(eco.tablero.min()), min_val)
                self.assertLess(int(eco.tablero.max()), k)

                if modo == "vecindad":
                    self.assertTrue(np.all(hist["fraccion_vacia"] == 0.0))

                self.assertTrue(np.all(hist["entropia"] >= 0.0))
                self.assertTrue(np.all(hist["entropia"] <= 1.0))
                self.assertTrue(np.all(hist["fronteras_activas"] >= 0.0))
                self.assertTrue(np.all(hist["fronteras_activas"] <= 1.0))

    def test_metricas_casos_borde(self) -> None:
        vacio = np.full((10, 10), -1, dtype=np.int8)
        props_vacio = proporciones_estrategias(vacio, 3)
        self.assertTrue(np.allclose(props_vacio, np.zeros(3)))
        self.assertEqual(entropia_biodiversidad(props_vacio), 0.0)
        self.assertEqual(especies_vivas(props_vacio), 0)
        self.assertEqual(densidad_fronteras(vacio), 0.0)

        uniforme = np.array([1 / 3, 1 / 3, 1 / 3])
        self.assertAlmostEqual(entropia_biodiversidad(uniforme), 1.0, places=7)
        self.assertEqual(especies_vivas(uniforme), 3)

        monopolio = np.array([0.0, 1.0, 0.0])
        self.assertEqual(entropia_biodiversidad(monopolio), 0.0)
        self.assertEqual(especies_vivas(monopolio), 1)

    def test_validacion_parametros_motor(self) -> None:
        a = matriz_rps()
        with self.assertRaises(ValueError):
            EcosistemaCiclico(a, lado=2)
        with self.assertRaises(ValueError):
            EcosistemaCiclico(a, temperatura=-1.0)
        with self.assertRaises(ValueError):
            EcosistemaCiclico(a, movilidad=1.5)
        with self.assertRaises(ValueError):
            EcosistemaCiclico(a, modo="otro")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
