# EXP008 — Evaluación headless del agente

## Objetivo

Medir el rendimiento del agente V3 Local Event sin interfaz gráfica ni pausas artificiales, sobre 100 mapas independientes de entrenamiento y validación.

## Metodología

Se utilizó la semilla 2028, un mapa nuevo por episodio y el planner configurado con horizonte 10, 1.024 muestras, `gamma=0,99`, Reward Clipping, Visit Penalty, Imagined Loop Penalty, Warm Start, Goal Consistency y Collision Penalty.

## Resultados

| Métrica | Resultado |
|---|---:|
| Episodios | 100 |
| Éxitos | 100 |
| Fallos | 0 |
| Success Rate | 100 % |
| Average Steps | 6,48 |
| Average Reward | 9,6975 |
| Average Collisions | 0,03 |
| Repeated Visits | 0,04 |
| Planning Loops | 0 |
| Prediction Accuracy | 100 % |
| Planning Latency | 20,65 ms |

## Interpretación

El modelo resolvió todos los episodios de esta muestra con muy pocas colisiones y sin bucles detectados. Es una evaluación independiente respecto de los mapas de entrenamiento y validación, pero sigue siendo una muestra de 100 episodios.

## Limitaciones

No se evaluaron 1.000 episodios ni un agente aleatorio con los mismos mapas. El CSV contiene la configuración y los mapas evaluados para reproducir esta ejecución.

## Archivos

- [Resumen JSON](results_v3_local_event.json)
- [Registro CSV](episodes_v3_local_event.csv)
