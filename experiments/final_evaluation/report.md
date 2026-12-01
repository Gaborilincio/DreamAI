# Evaluación final — V3 Local Event

## Objetivo

Medir el rendimiento del agente final en 1.000 episodios headless sobre mapas independientes, sin modificar pesos, entorno ni configuración del planner.

## Configuración

| Parámetro | Valor |
|---|---:|
| Modelo | `v3_local_event` |
| Semilla | 2028 |
| Episodios | 1.000 |
| Horizonte | 10 |
| Futuros por planificación | 1.024 |
| Gamma | 0,99 |
| Reward Clipping | Activado |
| Visit Penalty | 0,3 |
| Imagined Loop Penalty | 0,1 |
| Warm Start | Activado |
| Goal Consistency | Activado |
| Collision Penalty | 1,0 |

## Resultados

| Métrica | Resultado |
|---|---:|
| Success Rate | 100 % (1.000/1.000) |
| Average Steps | 6,284 |
| Average Reward | 9,6712 |
| Average Collisions | 0,068 |
| Repeated Visits | 0,095 |
| Planning Loops | 0,007 |
| Prediction Accuracy | 100 % |
| Planning Latency | 23,21 ms |

## Interpretación

El modelo final resolvió todos los episodios de la evaluación. Las colisiones y revisitas fueron bajas, y los bucles detectados fueron prácticamente nulos.

Este resultado respalda la utilidad de la representación local en la distribución de mapas evaluada. No demuestra generalización a entornos con otra densidad, dinámica o semántica de obstáculos.

## Limitaciones

No se ejecutó un baseline aleatorio con exactamente los mismos mapas. Tampoco se compararon V2, V3 y V3 Local Event mediante este mismo protocolo de 1.000 episodios; por eso no se presenta una comparación causal entre versiones.

## Archivos

- [Resultados agregados](results.json)
- [Registro de episodios](episodes.csv)
