# EXP004 — Clasificación discreta de desplazamientos (V3)

## Contexto y objetivo

V2 utilizaba regresión continua de coordenadas. EXP004 reemplazó el cabezal espacial por cinco clases de desplazamiento para evitar predicciones intermedias o movimientos superiores a una casilla.

## Hipótesis

La clasificación discreta debería representar mejor las transiciones de la cuadrícula. Esta hipótesis fue evaluada mediante validación sobre 100 mapas.

## Variables y controles

- **Independiente:** cabezal espacial discreto.
- **Dependientes:** exactitud de movimiento, eventos, colisiones y métricas de planificación.
- **Controladas:** 500 mapas, 400/100, 40.000/10.000 experiencias, 50 épocas, batch 64, Adam, learning rate `0,001`, semilla 42.

## Arquitectura

MLP 68+4 → 128 → 128. Cabezal de movimiento de 5 logits, recompensa continua y terminación binaria. Parámetros: **26.759**. La pérdida usa CrossEntropy para movimiento, MSE para recompensa y BCEWithLogits para terminación.

## Resultados

| Métrica | Resultado |
|---|---:|
| Position Accuracy | 81,88 % |
| Valid Movement Accuracy | 86,98 % |
| Obstacle Collision Accuracy | 26,99 % |
| Boundary Collision Accuracy | 99,21 % |
| Validation Loss | 0,567158 |

![Pérdida total](total_loss.png)  
![Pérdida de posición](position_loss.png)  
![Matriz de desplazamientos](movement_confusion_matrix.png)

## Análisis

Los movimientos libres y los límites se predicen razonablemente, pero la clase quieto mezcla colisiones y límites. El modelo confunde especialmente las colisiones con obstáculos con movimientos válidos.

## Limitaciones y conclusión

La clasificación discreta no resolvió por sí sola la interpretación espacial del mapa global aplanado. Los resultados corregidos están en [results_corrected.json](results_corrected.json). Esto motivó un cabezal de colisión y posteriormente una representación local.
