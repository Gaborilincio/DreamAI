# EXP004-E / EXP006 — Clasificación explícita de eventos

## Contexto

La clase de desplazamiento quieto agrupaba obstáculos y límites. Esta variante añadió cuatro eventos: límite, obstáculo, movimiento y objetivo.

## Objetivo e hipótesis

Separar los eventos debería permitir medir y aprender diferencias entre colisiones con obstáculos y colisiones con límites.

## Arquitectura y metodología

MLP V3 con cabezal de 4 eventos. Parámetros: **27.275**. Se conservaron los cabezales de movimiento, recompensa y terminación. El diagnóstico independiente evaluó 100 mapas y 22.000 transiciones.

## Resultados de diagnóstico

| Evento | Precision | Recall | F1 |
|---|---:|---:|---:|
| Límite | 99,39 % | 99,96 % | 99,68 % |
| Obstáculo | 27,45 % | 25,66 % | 26,52 % |
| Movimiento | 89,16 % | 89,92 % | 89,54 % |
| Objetivo | 100 % | 100 % | 100 % |

| Diagnóstico | Resultado |
|---|---:|
| Exactitud general de eventos | 84,25 % |
| Colisión predicha con desplazamiento | 5,44 % |
| Movimiento hacia casilla ocupada | 10,34 % |
| Acción incompatible | 12,55 % |
| Contradicciones entre cabezales | 13,90 % |

![Matriz de eventos](event_confusion_matrix.png)  
![Matriz de desplazamientos](movement_confusion_matrix.png)

## Análisis y conclusión

La separación de eventos confirmó que el error estaba concentrado en obstáculos. El modelo aprendía límites y movimientos, pero confundía obstáculos con movimiento libre. Esto justificó introducir una representación espacial local.

## Limitaciones

El diagnóstico mide predicciones de un paso. No prueba por sí solo el rendimiento del planner a múltiples pasos.
