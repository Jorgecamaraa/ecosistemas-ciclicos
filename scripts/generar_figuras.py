"""Genera de forma determinista los GIFs animados y figuras PNG del repositorio en assets/."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ecosistemas_ciclicos.juegos import (
    NOMBRES_RPS,
    calcular_equilibrio_nash,
    matriz_rps,
    matriz_rpsls,
)
from ecosistemas_ciclicos.metricas import especies_vivas
from ecosistemas_ciclicos.motor import EcosistemaCiclico
from ecosistemas_ciclicos.visualizacion import (
    graficar_paradoja_mas_fuerte,
    graficar_transiciones_movilidad_temperatura,
    guardar_gif_simulacion,
)

CARPETA_ASSETS = RAIZ / "assets"


def generar_gifs() -> None:
    print("1/4 Generando assets/espirales_rps.gif ...", flush=True)
    eco_rps = EcosistemaCiclico(
        matriz_rps(),
        lado=170,
        temperatura=0.20,
        movilidad=0.76,
        modo="may_leonard",
        semilla=42,
    )
    ruta_rps = guardar_gif_simulacion(
        eco_rps,
        CARPETA_ASSETS / "espirales_rps.gif",
        n_frames=56,
        barridos_por_frame=18,
        barridos_calentamiento=120,
        escala=2,
        fps=14,
    )
    m_rps = eco_rps.estado_metricas()
    print(
        f"    Listo: {ruta_rps.name} ({ruta_rps.stat().st_size / 1024:.1f} KB) | "
        f"especies vivas={m_rps['especies_vivas']} | props={np.round(m_rps['proporciones'], 3)}",
        flush=True,
    )

    print("2/4 Generando assets/espirales_lagarto_spock.gif ...", flush=True)
    eco_rpsls = EcosistemaCiclico(
        matriz_rpsls(),
        lado=170,
        temperatura=0.20,
        movilidad=0.52,
        modo="may_leonard",
        semilla=108,
    )
    ruta_rpsls = guardar_gif_simulacion(
        eco_rpsls,
        CARPETA_ASSETS / "espirales_lagarto_spock.gif",
        n_frames=56,
        barridos_por_frame=18,
        barridos_calentamiento=120,
        escala=2,
        fps=14,
    )
    m_rpsls = eco_rpsls.estado_metricas()
    print(
        f"    Listo: {ruta_rpsls.name} ({ruta_rpsls.stat().st_size / 1024:.1f} KB) | "
        f"especies vivas={m_rpsls['especies_vivas']} | props={np.round(m_rpsls['proporciones'], 3)}",
        flush=True,
    )


def generar_paradoja() -> None:
    print("3/4 Generando assets/paradoja_mas_fuerte.png ...", flush=True)
    pesos_mod = (2.5, 0.8, 1.5)
    pesos_ext = (4.0, 0.5, 2.0)

    a_mod = matriz_rps(pesos_mod)
    a_ext = matriz_rps(pesos_ext)
    nash_mod, _ = calcular_equilibrio_nash(a_mod)
    nash_ext, _ = calcular_equilibrio_nash(a_ext)

    eco_mod = EcosistemaCiclico(
        a_mod,
        lado=170,
        temperatura=0.18,
        movilidad=0.12,
        modo="may_leonard",
        semilla=17,
    )
    hist_mod = eco_mod.ejecutar(barridos=700, cada=10)

    eco_ext = EcosistemaCiclico(
        a_ext,
        lado=140,
        temperatura=0.15,
        movilidad=0.35,
        modo="may_leonard",
        semilla=11,
    )
    hist_ext = eco_ext.ejecutar(barridos=220, cada=4)

    ruta = graficar_paradoja_mas_fuerte(
        eco_mod.tablero,
        hist_mod,
        nash_mod,
        pesos_mod,
        eco_ext.tablero,
        hist_ext,
        nash_ext,
        pesos_ext,
        NOMBRES_RPS,
        CARPETA_ASSETS / "paradoja_mas_fuerte.png",
    )
    print(
        f"    Listo: {ruta.name} ({ruta.stat().st_size / 1024:.1f} KB) | "
        f"mod final={np.round(hist_mod['proporciones'][-1], 3)} (Nash={np.round(nash_mod, 3)}) | "
        f"ext final={np.round(hist_ext['proporciones'][-1], 3)}",
        flush=True,
    )


def generar_transiciones() -> None:
    print("4/4 Generando assets/transicion_movilidad_temperatura.png ...", flush=True)
    a_sim = matriz_rps()
    movilidades = np.array([0.10, 0.25, 0.40, 0.52, 0.62, 0.70, 0.78, 0.85, 0.92, 0.97])
    n_semillas_mov = 6

    entropia_media = np.zeros_like(movilidades)
    entropia_std = np.zeros_like(movilidades)
    tasa_coexistencia = np.zeros_like(movilidades)

    for i, m in enumerate(movilidades):
        ents = []
        coexs = []
        for s in range(n_semillas_mov):
            eco = EcosistemaCiclico(
                a_sim,
                lado=70,
                temperatura=0.20,
                movilidad=float(m),
                modo="may_leonard",
                semilla=1000 + i * 31 + s,
            )
            eco.paso(600)
            est = eco.estado_metricas()
            ents.append(float(est["entropia"]))
            coexs.append(1.0 if especies_vivas(est["proporciones"]) == 3 else 0.0)
        entropia_media[i] = float(np.mean(ents))
        entropia_std[i] = float(np.std(ents))
        tasa_coexistencia[i] = float(np.mean(coexs))

    datos_mov = {
        "movilidades": movilidades,
        "entropia_media": entropia_media,
        "entropia_std": entropia_std,
        "tasa_coexistencia": tasa_coexistencia,
    }

    pesos_asim = (2.5, 0.8, 1.5)
    a_asim = matriz_rps(pesos_asim)
    nash_asim, _ = calcular_equilibrio_nash(a_asim)
    temperaturas = np.array([0.08, 0.18, 0.40, 0.80, 1.60, 3.20, 6.40])
    n_semillas_temp = 4

    props_media = np.zeros((temperaturas.size, 3), dtype=float)
    fronteras_media = np.zeros(temperaturas.size, dtype=float)

    for i, temp in enumerate(temperaturas):
        props_corridas = []
        front_corridas = []
        for s in range(n_semillas_temp):
            eco = EcosistemaCiclico(
                a_asim,
                lado=90,
                temperatura=float(temp),
                movilidad=0.12,
                modo="may_leonard",
                semilla=2000 + i * 29 + s,
            )
            eco.paso(320)
            hist = eco.ejecutar(barridos=180, cada=20)
            props_corridas.append(hist["proporciones"].mean(axis=0))
            front_corridas.append(float(hist["fronteras_activas"].mean()))
        props_media[i] = np.mean(props_corridas, axis=0)
        fronteras_media[i] = float(np.mean(front_corridas))

    datos_temp = {
        "temperaturas": temperaturas,
        "proporciones_media": props_media,
        "fronteras_media": fronteras_media,
    }

    ruta = graficar_transiciones_movilidad_temperatura(
        datos_mov,
        datos_temp,
        NOMBRES_RPS,
        nash_asim,
        CARPETA_ASSETS / "transicion_movilidad_temperatura.png",
    )
    print(
        f"    Listo: {ruta.name} ({ruta.stat().st_size / 1024:.1f} KB) | "
        f"H(m=0.25)={entropia_media[1]:.2f}, H(m=0.70)={entropia_media[5]:.2f}, H(m=0.97)={entropia_media[-1]:.2f}",
        flush=True,
    )


def main() -> None:
    t0 = time.perf_counter()
    CARPETA_ASSETS.mkdir(parents=True, exist_ok=True)
    generar_gifs()
    generar_paradoja()
    generar_transiciones()
    print(f"Todas las figuras y GIFs se generaron en {time.perf_counter() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
