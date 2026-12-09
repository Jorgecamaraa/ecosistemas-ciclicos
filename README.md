# Ecosistemas Cíclicos en 2D: Teoría de Juegos y Mecánica Estadística

Simulador espacial y laboratorio interactivo de **Piedra-Papel-Tijera** (3 estrategias) y **Piedra-Papel-Tijera-Lagarto-Spock** (5 estrategias) sobre una cuadrícula periódica $L \times L$. El proyecto conecta **teoría de juegos** (matrices antisimétricas, equilibrio de Nash minimax y dinámica del replicador) con **mecánica estadística** (cadenas de Markov locales, regla de transición de Boltzmann-Fermi y transiciones de fase por movilidad y temperatura).

| Piedra-Papel-Tijera (3 especies) | Piedra-Papel-Tijera-Lagarto-Spock (5 especies) |
| :---: | :---: |
| ![Espirales RPS](assets/espirales_rps.gif) | ![Espirales Lagarto-Spock](assets/espirales_lagarto_spock.gif) |
| *Toro 170×170, m = 0.76, T = 0.20* | *Toro 170×170, m = 0.52, T = 0.20* |

---

## El modelo matemático en tres piezas simples

1. **Matriz de pagos antisimétrica y equilibrio de Nash**
   Cada estrategia $i \in \{0, \dots, K-1\}$ tiene una fuerza de ataque $w_i > 0$. Si la estrategia $i$ vence a $j$, entonces $A_{ij} = +w_i$ y $A_{ji} = -w_i$ (juego de suma cero, $A^\top = -A$).
   El equilibrio de Nash en estrategias mixtas se resuelve de forma general mediante programación lineal minimax (`scipy.optimize.linprog` con HiGHS), y para 3 estrategias admite la forma cerrada exacta:

   $$\mathbf{x}^* = \frac{1}{w_R + w_P + w_S}\,(w_S,\; w_R,\; w_P)$$

   donde $R = \text{Piedra}$, $P = \text{Papel}$ y $S = \text{Tijera}$.

2. **Regla de Boltzmann / Fermi-Dirac (temperatura $T$)**
   En lugar de asumir decisiones deterministas sin error, cuando dos vecinos interactúan con ventaja de pago $\Delta U$, la transición ocurre con probabilidad:

   $$P(\Delta U, T) = \frac{1}{1 + \exp(-\Delta U / T)}$$

   Con $T \to 0^+$ la dinámica es determinista (siempre gana la estrategia dominante); al aumentar $T$, crece la probabilidad de victorias por ruido térmico.

3. **Movilidad espacial ($m$) en un toro 2D**
   La actualización vectorizada divide el toro $L \times L$ en subredes de pares de vecinos disjuntos (conservando exactamente el número de individuos durante los intercambios, tanto para $L$ par como impar). En cada par vecino:
   - Con probabilidad $m$, ambos intercambian posición (difusión espacial).
   - Con probabilidad $1 - m$, interactúan según dos modos implementados:
     - `may_leonard`: incluye celdas vacías; el perdedor del duelo de Boltzmann deja un hueco y las estrategias vecinas se reproducen sobre los huecos (modelo clásico de ondas espirales).
     - `vecindad`: red 100 % ocupada; cada celda acumula su pago frente a sus 4 vecinos y copia estrategias según $\Delta U = U_{\text{vecino}} - U_{\text{propio}}$.

---

## Fenómenos emergentes demostrados

### 1. Autoorganización en ondas espirales
En el modelo de campo medio sin espacio (ecuación diferencial del replicador $\dot{x}_i = x_i (A\mathbf{x})_i$, incluida en `juegos.py`), las poblaciones oscilan de forma neutra sin estructura geométrica. Al colocar a los agentes en 2D con interacción local y movilidad moderada, la persecución cíclica genera **espirales rotatorias estables** que sostienen la coexistencia de las 3 o 5 especies.

### 2. La paradoja del más fuerte (*supervivencia del más débil*)
De la fórmula $\mathbf{x}^* \propto (w_S, w_R, w_P)$ se deduce un resultado contraintuitivo: **hacer más letal a Piedra ($w_R$ alto) no aumenta la población de Piedra, sino la de Papel**. Al exterminar rápido a Tijera, Piedra elimina al único depredador que mantenía a raya a Papel.

![La Paradoja del Más Fuerte](assets/paradoja_mas_fuerte.png)

- **Arriba (`w = (2.5, 0.8, 1.5)`, `m = 0.12`):** Papel es la estrategia más débil (`w = 0.8`), pero domina casi la mitad del ecosistema 2D oscilando alrededor del equilibrio teórico de Nash (`52.1 %`).
- **Abajo (`w = (4.0, 0.5, 2.0)`, `m = 0.35`):** Si Piedra se vuelve demasiado agresiva, aniquila a Tijera en los primeros barridos, se queda indefensa frente a Papel y **provoca su propia extinción total** (`100 %` Papel).

### 3. Transiciones por movilidad crítica ($m$) y temperatura ($T$)

![Transiciones por movilidad y temperatura](assets/transicion_movilidad_temperatura.png)

- **Movilidad crítica ($m$, izquierda):** Al subir la difusión espacial $m$, la longitud de onda de las espirales crece hasta superar el tamaño de la cuadrícula. Al cruzar el umbral crítico, las 3 especies ya no logran coexistir y la entropía de biodiversidad $H$ cae abruptamente hacia `0`.
- **Ruptura térmica ($T$, derecha):** En el ecosistema asimétrico (`w = (2.5, 0.8, 1.5)`), para temperaturas bajas ($T \lesssim 0.4$) las tres especies coexisten cerca de las líneas punteadas de Nash. Al elevar $T$ por encima de `0.8`, las victorias aleatorias por ruido térmico destruyen la persecución cíclica y el sistema se absorbe en la especie menos expuesta a duelos.

---

## Instalación y ejecución en Windows (PowerShell)

Requisitos comprobados: Python 3.11+ (`numpy`, `scipy`, `matplotlib`, `pillow`, `streamlit`).

```powershell
# Opcional: crear entorno virtual e instalar dependencias
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Abrir el laboratorio interactivo (Streamlit)

```powershell
python -m streamlit run app.py
```

### Regenerar los GIFs y las figuras de `assets/`

```powershell
python scripts/generar_figuras.py
```

*(Tiempo aproximado de ejecución completa con semillas fijas: ~2–3 minutos).*

### Ejecutar la suite de pruebas

```powershell
python -m unittest discover -s tests -v
```

---

## Estructura del proyecto

```text
ecosistemas-ciclicos/
├── app.py                              # Laboratorio interactivo en Streamlit
├── ecosistemas_ciclicos/
│   ├── juegos.py                       # Matrices 3x3 y 5x5, Nash (LP y cerrado), Boltzmann y ODE replicador
│   ├── motor.py                        # Cadena de Markov 2D vectorizada (may_leonard y vecindad)
│   ├── metricas.py                     # Proporciones, entropía de Shannon, especies vivas y fronteras
│   └── visualizacion.py                # Paleta de alto contraste, render RGB, GIFs y gráficas Matplotlib
├── scripts/
│   └── generar_figuras.py              # Reproducción determinista de los GIFs y PNGs en assets/
├── assets/                             # GIFs y figuras mostradas en este README
└── tests/                              # Pruebas unitarias (juegos, motor, visualización y app Streamlit)
```

---

## Referencias

- Reichenbach, T., Mobilia, M., & Frey, E. (2007). *Mobility promotes and jeopardizes biodiversity in rock-paper-scissors games*. Nature, 448(7157), 1046–1049.
- Frean, M., & Abraham, E. R. (2001). *Rock–scissors–paper and the survival of the weakest*. Proceedings of the Royal Society B, 268(1474), 1323–1327.
- Szabó, G., & Fáth, G. (2007). *Evolutionary games on graphs*. Physics Reports, 446(4–6), 97–216.
