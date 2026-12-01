# DreamAI

DreamAI es un proyecto experimental de Ingeniería de IA sobre **World Models**, **Model-Based Reinforcement Learning (MBRL)** y **Model Predictive Control (MPC)**. El agente aprende un modelo neuronal de un entorno discreto, imagina consecuencias de acciones y ejecuta la primera acción de la secuencia con mayor retorno predicho.

## Estado actual

El mejor resultado disponible corresponde a `v3_local_event`: una MLP con una ventana espacial local `3×3` centrada en el agente. En una evaluación headless de 1.000 mapas independientes obtuvo 100 % de éxito, 0,007 bucles y 0,068 colisiones promedio. Estos resultados son experimentales y están limitados a la distribución evaluada.

## Arquitectura

```mermaid
flowchart LR
    subgraph Entrenamiento
        E[Environment] --> T[Transiciones]
        T --> R[Replay Buffer]
        R --> W[World Model]
        W --> L[Pérdidas y métricas]
    end
    subgraph Inferencia
        E2[Estado real] --> W2[World Model]
        W2 --> A[Representación local 3×3]
        A --> P[Random Shooting MPC]
        P --> S[Acción seleccionada]
        S --> E2
    end
    L --> W
    E --> E2
```

El flujo de entrenamiento usa transiciones generadas artificialmente. El flujo de inferencia usa el checkpoint aprendido; no entrena una política con futuros imaginados.

## World Model final: V3 Local Event

- Estado global: 68 características (`4` posiciones y `64` celdas del mapa).
- Representación local: ventana `3×3` de obstáculos y límites, `9` características adicionales.
- Entrada interna: `77` características + `4` acciones One-Hot.
- Capas ocultas: `128 → 128`, ReLU.
- Cabezal de desplazamiento: 5 clases.
- Cabezal de recompensa: regresión escalar.
- Cabezal de evento: límite, obstáculo, movimiento, objetivo.
- Cabezal de terminación: logit binario.
- Parámetros entrenables: **28.427**.

Pérdidas: CrossEntropy para desplazamiento y evento, MSE para recompensa y BCEWithLogits para terminación, con pesos iniciales 1,0.

## Planificación predictiva

`Planner` usa Random Shooting MPC con 1.024 secuencias, horizonte 10 y `gamma=0,99`. Incluye:

- Reward Clipping.
- Visit Penalty (`0,3`).
- Imagined Loop Penalty (`0,1`).
- Warm Start.
- Goal Consistency.
- Collision Penalty (`1,0`).

El World Model es neuronal; las penalizaciones, memoria de visitas y warm start son mecanismos del planner, no aprendizaje adicional.

## Evolución experimental

| Versión | Problema | Modificación | Resultado |
|---|---|---|---|
| V1 / EXP001 | Sobreajuste con un mapa | Entorno estático | Validación total ≈ 2,59 |
| V2 / EXP002 | Poca diversidad | 500 mapas variables | Validación cercana a entrenamiento |
| V3 / EXP004 | Regresión espacial continua | Desplazamiento discreto | Obstáculos: 26,99 % |
| V3 Collision | Colisión binaria insuficiente | Cabezal de colisión | F1 de colisión: 63,20 % |
| V3 Event / EXP006 | Obstáculo y límite mezclados | 4 eventos explícitos | F1 de obstáculos: 26,52 % |
| V3 Local / EXP007 | Mapa global difícil de interpretar | Ventana local 3×3 | Validación de eventos: 100 % |

## Instalación

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
pip install -r requirements.txt
```

Se utiliza Python 3.14, PyTorch, NumPy, Matplotlib, Tqdm, pygame-ce y Pytest.

## Comandos

Entrenamiento:

```bash
python train.py --version v3_local_event
```

Modelos disponibles: `v2`, `v3`, `v3_collision`, `v3_event`, `v3_local_event`.

Evaluación del agente sin interfaz:

```bash
python evaluate_agent.py --model v3_local_event --episodes 1000 --output-dir experiments/final_evaluation
```

Diagnóstico de transiciones:

```bash
python evaluate.py
```

Simulación interactiva:

```bash
python simulation.py --model v3_local_event
```

Pruebas:

```bash
pytest
```

## Controles de simulación

`ESPACIO` pausa · `R` reinicia · `N` genera mapa · `F` futuros · `H` heatmap · `C` clipping · `V` visitas · `B` ciclos · `W` warm start · `G` consistencia · `↑/↓` horizonte · `←/→` muestras · `+/-` velocidad · `ESC` salir.

## Estructura

```text
DreamAI/
├── environment.py
├── world_model.py
├── replay_buffer.py
├── planner.py
├── train.py
├── evaluate.py
├── evaluate_agent.py
├── simulation.py
├── models/
├── experiments/
├── tests/
├── docs/
├── requirements.txt
└── README.md
```

## Reproducibilidad y limitaciones

Los entrenamientos principales usan semilla `42`, 500 mapas, división 400/100, 100 experiencias por mapa, 50 épocas y batch 64. La evaluación final usa semilla `2028` y 1.000 mapas independientes. No se ha ejecutado un baseline aleatorio equivalente ni una comparación controlada de 1.000 episodios para todas las versiones.

El entorno es una cuadrícula pequeña con obstáculos estáticos. La representación local usa conocimiento estructural del mapa; Random Shooting MPC puede acumular errores a horizontes largos y el modelo no estima incertidumbre.

## Referencias

- Ha, D. y Schmidhuber, J. (2018). [World Models](https://arxiv.org/abs/1803.10122).
- Hafner, D. et al. (2020). [Dream to Control](https://arxiv.org/abs/1912.01603).
- Sutton, R. S. y Barto, A. G. (2018). *Reinforcement Learning: An Introduction*.
- Rawlings, J. B., Mayne, D. Q. y Diehl, M. (2017). *Model Predictive Control: Theory, Computation, and Design*.

## Documentación

- [Índice de experimentos](experiments/README.md)
- [Informe científico](docs/research_report.md)
