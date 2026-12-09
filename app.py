"""Laboratorio interactivo en Streamlit para ecosistemas cíclicos 2D."""

from __future__ import annotations

import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ecosistemas_ciclicos.juegos import (
    NOMBRES_RPS,
    NOMBRES_RPSLS,
    calcular_equilibrio_nash,
    matriz_rps,
    matriz_rpsls,
)
from ecosistemas_ciclicos.motor import EcosistemaCiclico
from ecosistemas_ciclicos.visualizacion import (
    COLOR_VACIO_HEX,
    colores_estrategias,
    graficar_series_poblacion,
    tablero_a_rgb,
)

st.set_page_config(
    page_title="Ecosistemas Cíclicos 2D",
    layout="wide",
)

PRESETS: dict[str, dict[str, Any]] = {
    "Espirales clásicas (3 especies)": {
        "juego": "Piedra-Papel-Tijera (3)",
        "modo": "may_leonard",
        "temperatura": 0.20,
        "movilidad": 0.72,
        "lado": 140,
        "pesos": [1.0, 1.0, 1.0],
        "semilla": 42,
    },
    "Lagarto-Spock (5 especies)": {
        "juego": "Piedra-Papel-Tijera-Lagarto-Spock (5)",
        "modo": "may_leonard",
        "temperatura": 0.20,
        "movilidad": 0.52,
        "lado": 140,
        "pesos": [1.0, 1.0, 1.0, 1.0, 1.0],
        "semilla": 108,
    },
    "Paradoja: el más débil domina": {
        "juego": "Piedra-Papel-Tijera (3)",
        "modo": "may_leonard",
        "temperatura": 0.18,
        "movilidad": 0.12,
        "lado": 140,
        "pesos": [2.5, 0.8, 1.5],
        "semilla": 17,
    },
    "Suicidio del más fuerte": {
        "juego": "Piedra-Papel-Tijera (3)",
        "modo": "may_leonard",
        "temperatura": 0.15,
        "movilidad": 0.35,
        "lado": 120,
        "pesos": [4.0, 0.5, 2.0],
        "semilla": 11,
    },
    "Colapso por exceso de movilidad": {
        "juego": "Piedra-Papel-Tijera (3)",
        "modo": "may_leonard",
        "temperatura": 0.20,
        "movilidad": 0.92,
        "lado": 100,
        "pesos": [1.0, 1.0, 1.0],
        "semilla": 7,
    },
    "Imitación por vecindad (red llena)": {
        "juego": "Piedra-Papel-Tijera (3)",
        "modo": "vecindad",
        "temperatura": 0.45,
        "movilidad": 0.10,
        "lado": 120,
        "pesos": [2.2, 0.9, 1.4],
        "semilla": 23,
    },
}


def _construir_matriz(juego: str, pesos: list[float]) -> tuple[np.ndarray, tuple[str, ...]]:
    if juego.startswith("Piedra-Papel-Tijera-Lagarto"):
        return matriz_rpsls(pesos), NOMBRES_RPSLS
    return matriz_rps(pesos), NOMBRES_RPS


def _iniciar_simulacion(cfg: dict[str, Any], barridos_iniciales: int = 30) -> None:
    matriz, nombres = _construir_matriz(cfg["juego"], cfg["pesos"])
    eco = EcosistemaCiclico(
        matriz_pagos=matriz,
        lado=int(cfg["lado"]),
        temperatura=float(cfg["temperatura"]),
        movilidad=float(cfg["movilidad"]),
        modo=cfg["modo"],
        semilla=int(cfg["semilla"]),
        nombres=nombres,
    )
    hist = eco.ejecutar(barridos=barridos_iniciales, cada=5)
    st.session_state["ecosistema"] = eco
    st.session_state["historial"] = hist
    st.session_state["config_activa"] = cfg


def _anexar_historial(eco: EcosistemaCiclico, barridos: int, cada: int = 5) -> None:
    nuevo = eco.ejecutar(barridos=barridos, cada=cada)
    prev = st.session_state["historial"]
    st.session_state["historial"] = {
        "barrido": np.concatenate([prev["barrido"], nuevo["barrido"][1:]]),
        "proporciones": np.vstack([prev["proporciones"], nuevo["proporciones"][1:]]),
        "fraccion_vacia": np.concatenate([prev["fraccion_vacia"], nuevo["fraccion_vacia"][1:]]),
        "entropia": np.concatenate([prev["entropia"], nuevo["entropia"][1:]]),
        "fronteras_activas": np.concatenate([prev["fronteras_activas"], nuevo["fronteras_activas"][1:]]),
    }


def _leyenda_html(nombres: tuple[str, ...], incluir_vacio: bool) -> str:
    cols = colores_estrategias(len(nombres))
    items = [
        f"<span style='display:inline-flex;align-items:center;margin-right:14px;font-size:0.92rem;'>"
        f"<span style='width:12px;height:12px;background:{cols[i]};display:inline-block;"
        f"border-radius:2px;margin-right:6px;'></span>{nombres[i]}</span>"
        for i in range(len(nombres))
    ]
    if incluir_vacio:
        items.append(
            f"<span style='display:inline-flex;align-items:center;font-size:0.92rem;'>"
            f"<span style='width:12px;height:12px;background:{COLOR_VACIO_HEX};display:inline-block;"
            f"border:1px solid #64748B;border-radius:2px;margin-right:6px;'></span>Vacío</span>"
        )
    return "<div style='margin:6px 0 12px 0;'>" + "".join(items) + "</div>"


st.title("Ecosistemas Cíclicos en 2D: Teoría de Juegos + Mecánica Estadística")
st.caption(
    "Piedra-Papel-Tijera y Lagarto-Spock sobre un toro 2D con regla de Boltzmann "
    "P = 1 / (1 + exp(-ΔU / T)) y difusión espacial."
)

with st.sidebar:
    st.header("Configuración")
    preset_nombre = st.selectbox("Escenario preconfigurado", list(PRESETS.keys()))
    preset = PRESETS[preset_nombre]

    if st.session_state.get("preset_previo") != preset_nombre:
        st.session_state["preset_previo"] = preset_nombre
        st.session_state["w_juego"] = preset["juego"]
        st.session_state["w_modo"] = preset["modo"]
        st.session_state["w_temp"] = float(preset["temperatura"])
        st.session_state["w_mov"] = float(preset["movilidad"])
        st.session_state["w_lado"] = int(preset["lado"])
        st.session_state["w_semilla"] = int(preset["semilla"])
        for idx, val in enumerate(preset["pesos"]):
            st.session_state[f"w_peso_{idx}"] = float(val)

    juego = st.radio(
        "Tipo de juego",
        ["Piedra-Papel-Tijera (3)", "Piedra-Papel-Tijera-Lagarto-Spock (5)"],
        key="w_juego",
    )
    modo = st.radio(
        "Dinámica espacial",
        ["may_leonard", "vecindad"],
        format_func=lambda m: (
            "May-Leonard (duelos con espacios vacíos)"
            if m == "may_leonard"
            else "Vecindad (imitación por utilidad, red llena)"
        ),
        key="w_modo",
    )
    temperatura = st.slider("Temperatura de Boltzmann (T)", 0.0, 3.0, step=0.02, key="w_temp")
    movilidad = st.slider("Movilidad espacial (m)", 0.0, 0.98, step=0.02, key="w_mov")
    lado = st.slider("Tamaño de cuadrícula (L × L)", 40, 200, step=10, key="w_lado")
    semilla = st.number_input("Semilla aleatoria", min_value=0, max_value=99999, step=1, key="w_semilla")
    barridos_paso = st.slider("Barridos por bloque", 5, 100, value=25, step=5)

    nombres_act = NOMBRES_RPSLS if juego.startswith("Piedra-Papel-Tijera-Lagarto") else NOMBRES_RPS
    st.subheader("Fuerza de ataque (wᵢ)")
    pesos_actuales: list[float] = []
    for idx, nombre in enumerate(nombres_act):
        clave = f"w_peso_{idx}"
        if clave not in st.session_state:
            st.session_state[clave] = 1.0
        pesos_actuales.append(
            float(st.slider(nombre, 0.2, 4.5, step=0.1, key=clave))
        )

config_solicitada = {
    "juego": juego,
    "modo": modo,
    "temperatura": temperatura,
    "movilidad": movilidad,
    "lado": lado,
    "pesos": pesos_actuales,
    "semilla": int(semilla),
}

if "ecosistema" not in st.session_state or st.session_state.get("config_activa") != config_solicitada:
    _iniciar_simulacion(config_solicitada, barridos_iniciales=30)

col_btn1, col_btn2, col_btn3 = st.columns(3)
btn_reiniciar = col_btn1.button("Reiniciar simulación", width="stretch")
btn_avanzar = col_btn2.button("Avanzar un bloque", width="stretch")
btn_animar = col_btn3.button("Animar ráfaga (15 cuadros)", width="stretch")

if btn_reiniciar:
    _iniciar_simulacion(config_solicitada, barridos_iniciales=30)

eco: EcosistemaCiclico = st.session_state["ecosistema"]

col_izq, col_der = st.columns([1.05, 1.25], gap="large")

with col_izq:
    st.subheader("Tablero 2D")
    st.markdown(_leyenda_html(eco.nombres, incluir_vacio=(eco.modo == "may_leonard")), unsafe_allow_html=True)
    espacio_tablero = st.empty()

if btn_avanzar:
    _anexar_historial(eco, barridos=barridos_paso, cada=max(1, barridos_paso // 5))
elif btn_animar:
    for _ in range(15):
        _anexar_historial(eco, barridos=max(4, barridos_paso // 2), cada=max(2, barridos_paso // 4))
        espacio_tablero.image(
            tablero_a_rgb(eco.tablero, escala=2),
            caption=f"Barrido {eco.barridos_totales} | T={eco.temperatura:.2f}, m={eco.movilidad:.2f}",
            width="stretch",
        )
        time.sleep(0.03)

espacio_tablero.image(
    tablero_a_rgb(eco.tablero, escala=2),
    caption=f"Barrido {eco.barridos_totales} | T={eco.temperatura:.2f}, m={eco.movilidad:.2f}",
    width="stretch",
)

metricas = eco.estado_metricas()
with col_izq:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Barridos", f"{metricas['barrido']}")
    m2.metric("Especies vivas", f"{metricas['especies_vivas']} / {eco.n_estrategias}")
    m3.metric("Entropía H", f"{metricas['entropia']:.3f}")
    m4.metric("Fronteras activas", f"{metricas['fronteras_activas'] * 100:.1f} %")

nash_vec, valor_juego = calcular_equilibrio_nash(eco.matriz_pagos)
hist = st.session_state["historial"]

with col_der:
    st.subheader("Evolución poblacional frente al equilibrio de Nash")
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    graficar_series_poblacion(
        ax,
        hist["barrido"],
        hist["proporciones"],
        nombres=eco.nombres,
        equilibrio_nash=nash_vec,
        titulo="Fracción ocupada (%) — líneas punteadas = Equilibrio de Nash",
    )
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

    with st.expander("Matriz de pagos A y equilibrio de Nash"):
        df_matriz = pd.DataFrame(
            eco.matriz_pagos,
            index=list(eco.nombres),
            columns=list(eco.nombres),
        )
        st.dataframe(df_matriz.style.format("{:+.2f}"), width="stretch")

        df_nash = pd.DataFrame(
            {
                "Estrategia": list(eco.nombres),
                "Fuerza wᵢ": pesos_actuales,
                "Equilibrio Nash (%)": np.round(nash_vec * 100.0, 2),
                "Actual 2D (%)": np.round(metricas["proporciones"] * 100.0, 2),
            }
        )
        st.dataframe(df_nash, hide_index=True, width="stretch")
        st.markdown(
            f"Valor minimax del juego de suma cero: `{valor_juego:+.4f}`. "
            "En Piedra-Papel-Tijera asimétrico, el equilibrio exacto cumple "
            "`x* = (w_Tijera, w_Piedra, w_Papel) / (w_Piedra + w_Papel + w_Tijera)`: "
            "reforzar una estrategia termina beneficiando en equilibrio a su depredador."
        )
