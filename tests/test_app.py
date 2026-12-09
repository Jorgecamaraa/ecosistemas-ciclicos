"""Pruebas headless de integración para la aplicación interactiva de Streamlit."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

RUTA_APP = Path(__file__).resolve().parent.parent / "app.py"


class TestStreamlitApp(unittest.TestCase):
    def test_carga_inicial_y_avance_sin_excepciones(self) -> None:
        at = AppTest.from_file(str(RUTA_APP))
        at.run(timeout=30)
        self.assertEqual(len(at.exception), 0, f"Excepción en carga inicial: {at.exception}")
        self.assertGreaterEqual(len(at.metric), 4)
        self.assertEqual(at.metric[0].value, "30")

        # Clic en "Avanzar un bloque" (segundo botón)
        at.button[1].click().run(timeout=30)
        self.assertEqual(len(at.exception), 0, f"Excepción tras avanzar bloque: {at.exception}")
        self.assertEqual(at.metric[0].value, "55")

    def test_cambio_de_preset_lagarto_spock(self) -> None:
        at = AppTest.from_file(str(RUTA_APP))
        at.run(timeout=30)
        at.selectbox[0].select("Lagarto-Spock (5 especies)").run(timeout=30)
        self.assertEqual(len(at.exception), 0, f"Excepción al cambiar preset: {at.exception}")
        self.assertIn("/ 5", at.metric[1].value)


if __name__ == "__main__":
    unittest.main()
