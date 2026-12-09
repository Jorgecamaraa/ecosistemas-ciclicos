"""Visualización de tableros 2D, exportación de GIFs y gráficas en Matplotlib."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ecosistemas_ciclicos.motor import EcosistemaCiclico

# Usar backend no interactivo si aún no hay uno cargado en entorno sin pantalla
if matplotlib.get_backend().lower() in ("agg", "module://matplotlib_inline.backend_inline"):
    pass

COLOR_VACIO_HEX = "#0F172A"
COLORES_ESTRATEGIAS_HEX: tuple[str, ...] = (
    "#F94144",  # 0: Piedra (rojo coral)
    "#F9C74F",  # 1: Papel (dorado cálido)
    "#00BBF9",  # 2: Tijera (cian eléctrico)
    "#43AA8B",  # 3: Lagarto (verde esmeralda)
    "#9B5DE5",  # 4: Spock (violeta amatista)
)


def _hex_a_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


PALETA_RGB: np.ndarray = np.array(
    [_hex_a_rgb(COLOR_VACIO_HEX)] + [_hex_a_rgb(c) for c in COLORES_ESTRATEGIAS_HEX],
    dtype=np.uint8,
)


def colores_estrategias(n_estrategias: int) -> list[str]:
    """Devuelve la lista de colores hexadecimales para n_estrategias."""
    if n_estrategias <= len(COLORES_ESTRATEGIAS_HEX):
        return list(COLORES_ESTRATEGIAS_HEX[:n_estrategias])
    cmap = plt.get_cmap("tab10")
    return [matplotlib.colors.to_hex(cmap(i % 10)) for i in range(n_estrategias)]


def tablero_a_rgb(tablero: np.ndarray, escala: int = 2) -> np.ndarray:
    """Convierte el tablero 2D (-1..K-1) a una imagen RGB uint8 ampliada sin desenfoque."""
    if escala < 1:
        raise ValueError("escala debe ser un entero >= 1.")
    indices = np.clip(np.asarray(tablero, dtype=np.int32) + 1, 0, len(PALETA_RGB) - 1)
    rgb = PALETA_RGB[indices]
    if escala > 1:
        rgb = np.repeat(np.repeat(rgb, escala, axis=0), escala, axis=1)
    return rgb


def guardar_gif_simulacion(
    ecosistema: EcosistemaCiclico,
    ruta_gif: str | Path,
    n_frames: int = 56,
    barridos_por_frame: int = 18,
    barridos_calentamiento: int = 120,
    escala: int = 2,
    fps: int = 14,
) -> Path:
    """Ejecuta el ecosistema y guarda una animación GIF nítida con paleta indexada."""
    if n_frames < 1:
        raise ValueError("n_frames debe ser >= 1.")
    if barridos_por_frame < 1:
        raise ValueError("barridos_por_frame debe ser >= 1.")
    if fps < 1:
        raise ValueError("fps debe ser >= 1.")

    destino = Path(ruta_gif)
    destino.parent.mkdir(parents=True, exist_ok=True)

    if barridos_calentamiento > 0:
        ecosistema.paso(barridos_calentamiento)

    paleta_pil = np.zeros((256, 3), dtype=np.uint8)
    paleta_pil[: len(PALETA_RGB)] = PALETA_RGB
    paleta_plana = paleta_pil.flatten().tolist()

    cuadros: list[Image.Image] = []
    for idx in range(n_frames):
        if idx > 0:
            ecosistema.paso(barridos_por_frame)
        indices = np.clip(ecosistema.tablero.astype(np.int32) + 1, 0, len(PALETA_RGB) - 1).astype(np.uint8)
        if escala > 1:
            indices = np.repeat(np.repeat(indices, escala, axis=0), escala, axis=1)
        img = Image.fromarray(indices, mode="P")
        img.putpalette(paleta_plana)
        cuadros.append(img)

    duracion_ms = max(20, int(round(1000.0 / float(fps))))
    cuadros[0].save(
        destino,
        save_all=True,
        append_images=cuadros[1:],
        duration=duracion_ms,
        loop=0,
        optimize=True,
    )
    return destino


def graficar_tablero(
    ax: plt.Axes,
    tablero: np.ndarray,
    titulo: str = "",
    nombres: Sequence[str] | None = None,
    mostrar_leyenda: bool = False,
) -> None:
    """Dibuja un tablero 2D en un eje de Matplotlib con colores de alto contraste."""
    rgb = tablero_a_rgb(tablero, escala=1)
    ax.imshow(rgb, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
        spine.set_linewidth(1.0)
    if titulo:
        ax.set_title(titulo, fontsize=11, fontweight="bold", pad=8)
    if mostrar_leyenda and nombres is not None:
        cols = colores_estrategias(len(nombres))
        parches = [mpatches.Patch(color=cols[i], label=nombres[i]) for i in range(len(nombres))]
        if np.any(tablero == -1):
            parches.append(mpatches.Patch(color=COLOR_VACIO_HEX, label="Vacío"))
        ax.legend(
            handles=parches,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=min(len(parches), 4),
            frameon=False,
            fontsize=8.5,
        )


def graficar_series_poblacion(
    ax: plt.Axes,
    barridos: np.ndarray,
    proporciones: np.ndarray,
    nombres: Sequence[str],
    equilibrio_nash: np.ndarray | None = None,
    titulo: str = "",
) -> None:
    """Grafica la evolución temporal de proporciones frente al equilibrio teórico de Nash."""
    cols = colores_estrategias(len(nombres))
    for i, nombre in enumerate(nombres):
        ax.plot(barridos, proporciones[:, i] * 100.0, color=cols[i], linewidth=2.0, label=nombre)
        if equilibrio_nash is not None:
            ax.axhline(
                equilibrio_nash[i] * 100.0,
                color=cols[i],
                linestyle="--",
                linewidth=1.2,
                alpha=0.75,
            )

    ax.set_ylim(-2.0, 104.0)
    ax.set_xlim(float(barridos[0]), max(float(barridos[-1]), float(barridos[0]) + 1.0))
    ax.set_xlabel("Barridos Monte Carlo", fontsize=9.5)
    ax.set_ylabel("Población ocupada (%)", fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.35)
    if titulo:
        ax.set_title(titulo, fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.88, fontsize=8.5)


def graficar_paradoja_mas_fuerte(
    tablero_mod: np.ndarray,
    hist_mod: dict[str, np.ndarray],
    nash_mod: np.ndarray,
    pesos_mod: Sequence[float],
    tablero_ext: np.ndarray,
    hist_ext: dict[str, np.ndarray],
    nash_ext: np.ndarray,
    pesos_ext: Sequence[float],
    nombres: Sequence[str],
    ruta_png: str | Path,
) -> Path:
    """Genera la figura comparativa 2x2 de la Paradoja del Más Fuerte (Supervivencia del Más Débil)."""
    destino = Path(ruta_png)
    destino.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), gridspec_kw={"width_ratios": [1.0, 1.45]})
    fig.patch.set_facecolor("white")

    w_m = tuple(pesos_mod)
    w_e = tuple(pesos_ext)

    graficar_tablero(
        axes[0, 0],
        tablero_mod,
        titulo=f"Asimetría moderada: w = ({w_m[0]}, {w_m[1]}, {w_m[2]})",
        nombres=nombres,
        mostrar_leyenda=True,
    )
    graficar_series_poblacion(
        axes[0, 1],
        hist_mod["barrido"],
        hist_mod["proporciones"],
        nombres=nombres,
        equilibrio_nash=nash_mod,
        titulo=(
            f"El más débil (Papel, w={w_m[1]}) domina ≈ {nash_mod[1]*100:.1f} % "
            "(líneas punteadas = Nash)"
        ),
    )

    graficar_tablero(
        axes[1, 0],
        tablero_ext,
        titulo=f"Asimetría extrema: w = ({w_e[0]}, {w_e[1]}, {w_e[2]})",
        nombres=nombres,
        mostrar_leyenda=True,
    )
    graficar_series_poblacion(
        axes[1, 1],
        hist_ext["barrido"],
        hist_ext["proporciones"],
        nombres=nombres,
        equilibrio_nash=nash_ext,
        titulo=f"Piedra demasiado fuerte (w={w_e[0]}) provoca su propia extinción",
    )

    fig.suptitle(
        "La Paradoja del Más Fuerte (Supervivencia del Más Débil en 2D)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.94), h_pad=2.6, w_pad=1.8)
    fig.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return destino


def graficar_transiciones_movilidad_temperatura(
    datos_mov: dict[str, np.ndarray],
    datos_temp: dict[str, np.ndarray],
    nombres: Sequence[str],
    nash_asim: np.ndarray,
    ruta_png: str | Path,
) -> Path:
    """Genera figura de 2 paneles: colapso por movilidad m y desorden térmico por temperatura T."""
    destino = Path(ruta_png)
    destino.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    fig.patch.set_facecolor("white")

    # Panel izquierdo: Movilidad vs biodiversidad y tasa de coexistencia
    m_vals = datos_mov["movilidades"]
    ent_media = datos_mov["entropia_media"]
    ent_std = datos_mov["entropia_std"]
    coex = datos_mov["tasa_coexistencia"]

    ax1.plot(m_vals, ent_media, marker="o", color="#0077B6", linewidth=2.2, label="Entropía normalizada H")
    ax1.fill_between(
        m_vals,
        np.clip(ent_media - ent_std, 0.0, 1.0),
        np.clip(ent_media + ent_std, 0.0, 1.0),
        color="#0077B6",
        alpha=0.16,
    )
    ax1.plot(
        m_vals,
        coex,
        marker="s",
        linestyle="--",
        color="#F94144",
        linewidth=1.9,
        label="Fracción de corridas con 3 especies vivas",
    )
    ax1.set_title("Transición por Movilidad (m) en RPS simétrico", fontsize=11, fontweight="bold", pad=8)
    ax1.set_xlabel("Probabilidad de intercambio espacial (m)", fontsize=9.5)
    ax1.set_ylabel("Índice de coexistencia [0, 1]", fontsize=9.5)
    ax1.set_ylim(-0.04, 1.08)
    ax1.grid(True, linestyle=":", alpha=0.35)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=8.5)

    # Panel derecho: Temperatura de Boltzmann vs proporciones asimétricas y fronteras
    t_vals = datos_temp["temperaturas"]
    props_t = datos_temp["proporciones_media"] * 100.0
    fronteras_t = datos_temp["fronteras_media"] * 100.0

    cols = colores_estrategias(len(nombres))
    for i, nombre in enumerate(nombres):
        ax2.plot(t_vals, props_t[:, i], marker="o", color=cols[i], linewidth=2.1, label=nombre)
        ax2.axhline(nash_asim[i] * 100.0, color=cols[i], linestyle=":", linewidth=1.1, alpha=0.65)

    ax2.axhline(100.0 / len(nombres), color="#64748B", linestyle="--", linewidth=1.1, label="Simetría térmica (33.3 %)")
    ax2.set_xscale("log")
    ax2.set_title("Efecto de la Temperatura de Boltzmann (T)", fontsize=11, fontweight="bold", pad=8)
    ax2.set_xlabel("Temperatura T (escala logarítmica)", fontsize=9.5)
    ax2.set_ylabel("Población estacionaria (%)", fontsize=9.5)
    ax2.set_ylim(0.0, 75.0)
    ax2.grid(True, which="both", linestyle=":", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.plot(
        t_vals,
        fronteras_t,
        marker="^",
        color="#1E293B",
        linestyle="-.",
        linewidth=1.6,
        alpha=0.8,
        label="Fronteras activas (%)",
    )
    ax2_r.set_ylabel("Fronteras activas (%)", fontsize=9.5, color="#1E293B")
    ax2_r.set_ylim(0.0, 85.0)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.9, fontsize=8.0)

    fig.suptitle(
        "Parámetros de Mecánica Estadística: Movilidad Crítica y Ruido Térmico",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), w_pad=2.2)
    fig.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return destino
