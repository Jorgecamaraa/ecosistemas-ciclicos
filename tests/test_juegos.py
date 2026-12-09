"""Pruebas unitarias para matrices cíclicas, equilibrio de Nash, Boltzmann y replicador."""

from __future__ import annotations

import unittest

import numpy as np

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


class TestJuegos(unittest.TestCase):
    def test_matrices_son_antisimetricas_y_validas(self) -> None:
        a3 = matriz_rps()
        self.assertEqual(a3.shape, (3, 3))
        self.assertEqual(len(NOMBRES_RPS), 3)
        self.assertTrue(np.allclose(a3, -a3.T))
        self.assertEqual(a3[0, 2], 1.0)  # Piedra > Tijera
        self.assertEqual(a3[1, 0], 1.0)  # Papel > Piedra
        self.assertEqual(a3[2, 1], 1.0)  # Tijera > Papel

        a3_asim = matriz_rps((2.5, 0.8, 1.5))
        self.assertTrue(np.allclose(a3_asim, -a3_asim.T))
        self.assertEqual(a3_asim[0, 2], 2.5)
        self.assertEqual(a3_asim[1, 0], 0.8)
        self.assertEqual(a3_asim[2, 1], 1.5)

        a5 = matriz_rpsls()
        self.assertEqual(a5.shape, (5, 5))
        self.assertEqual(len(NOMBRES_RPSLS), 5)
        self.assertTrue(np.allclose(a5, -a5.T))
        # En el torneo regular de 5 especies, cada fila tiene 2 victorias (+1) y 2 derrotas (-1)
        self.assertTrue(np.all((a5 > 0).sum(axis=1) == 2))
        self.assertTrue(np.all((a5 < 0).sum(axis=1) == 2))

        a5_asim = matriz_rpsls((2.0, 1.2, 0.7, 1.5, 0.9))
        self.assertTrue(np.allclose(a5_asim, -a5_asim.T))

    def test_validacion_pesos_invalidos(self) -> None:
        with self.assertRaises(ValueError):
            matriz_rps((1.0, 0.0, 1.0))
        with self.assertRaises(ValueError):
            matriz_rps((1.0, -2.0, 1.0))
        with self.assertRaises(ValueError):
            matriz_rpsls((1.0, 1.0, 1.0))

    def test_nash_lp_coincide_con_formula_cerrada_rps(self) -> None:
        casos = [
            (1.0, 1.0, 1.0),
            (2.5, 0.8, 1.5),
            (4.0, 0.5, 2.0),
            (0.3, 3.1, 1.7),
        ]
        for pesos in casos:
            a = matriz_rps(pesos)
            x_cerrado = equilibrio_nash_rps_cerrado(pesos)
            x_lp, valor = calcular_equilibrio_nash(a)
            self.assertAlmostEqual(valor, 0.0, places=7)
            self.assertTrue(np.allclose(x_lp, x_cerrado, atol=1e-6))
            self.assertTrue(np.all(a.T @ x_lp >= -1e-7))

    def test_nash_rpsls_simetrico_y_asimetrico(self) -> None:
        a5 = matriz_rpsls()
        x5, valor = calcular_equilibrio_nash(a5)
        self.assertAlmostEqual(valor, 0.0, places=7)
        self.assertTrue(np.allclose(x5, np.full(5, 0.2), atol=1e-6))

        a5_asim = matriz_rpsls((3.0, 0.7, 1.4, 2.1, 0.9))
        x5_asim, valor_asim = calcular_equilibrio_nash(a5_asim)
        self.assertAlmostEqual(valor_asim, 0.0, places=7)
        self.assertAlmostEqual(float(x5_asim.sum()), 1.0, places=7)
        self.assertTrue(np.all(x5_asim >= -1e-9))
        self.assertTrue(np.all(a5_asim.T @ x5_asim >= -1e-7))

    def test_probabilidad_boltzmann_propiedades(self) -> None:
        # Simetría P(dU) + P(-dU) == 1
        for du in (0.0, 0.5, 1.7, 4.2):
            p_pos = probabilidad_boltzmann(du, 0.8)
            p_neg = probabilidad_boltzmann(-du, 0.8)
            self.assertAlmostEqual(p_pos + p_neg, 1.0, places=10)

        # Monotonía en delta_u
        valores = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
        probs = probabilidad_boltzmann(valores, 0.5)
        self.assertTrue(np.all(np.diff(probs) > 0.0))

        # Límite T = 0 (determinista)
        det = probabilidad_boltzmann(np.array([-1.0, 0.0, 2.0]), 0.0)
        self.assertTrue(np.allclose(det, np.array([0.0, 0.5, 1.0])))

        # Límite T muy grande -> 0.5
        alto = probabilidad_boltzmann(1.0, 1e6)
        self.assertAlmostEqual(alto, 0.5, places=5)

        with self.assertRaises(ValueError):
            probabilidad_boltzmann(1.0, -0.1)

    def test_replicador_ode_conservacion_y_punto_fijo(self) -> None:
        pesos = (2.5, 0.8, 1.5)
        a = matriz_rps(pesos)
        x_nash = equilibrio_nash_rps_cerrado(pesos)

        # Empezando en Nash debe permanecer estacionario
        t, y_nash = simular_replicador_ode(a, x_nash, t_max=15.0, n_puntos=100)
        self.assertEqual(t.shape, (100,))
        self.assertEqual(y_nash.shape, (100, 3))
        self.assertTrue(np.allclose(y_nash, x_nash, atol=1e-6))

        # Empezando fuera de Nash conserva suma == 1
        _, y_orb = simular_replicador_ode(a, (0.5, 0.3, 0.2), t_max=20.0, n_puntos=150)
        self.assertTrue(np.allclose(y_orb.sum(axis=1), 1.0, atol=1e-6))
        self.assertTrue(np.all(y_orb >= -1e-9))


if __name__ == "__main__":
    unittest.main()
