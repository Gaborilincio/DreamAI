# EXP004-C — Cabezal neuronal de colisión

## Contexto y objetivo

Se añadió un cabezal binario para predecir si una acción produce una colisión, manteniendo V3 y sin modificar el entorno.

## Hipótesis

Una señal auxiliar de colisión podría ayudar al planner a penalizar futuros peligrosos sin utilizar una máscara dura.

## Variables y controles

La variable independiente fue el cabezal de colisión. Se mantuvieron los mapas, hiperparámetros y división de V3.

## Arquitectura y entrenamiento

MLP V3 con cabezal adicional de colisión. Parámetros: **26.888**. La pérdida adicional fue BCEWithLogits sobre recompensas `-1,0`. El planner aplicó Collision Penalty `1,0`.

## Resultados

| Métrica | Resultado |
|---|---:|
| Position Accuracy | 82,69 % |
| Collision Accuracy | 81,66 % |
| Collision Precision | 60,39 % |
| Collision Recall | 66,29 % |
| Collision F1 | 63,20 % |
| Obstacle Collision Accuracy | 26,08 % |
| Boundary Collision Accuracy | 99,68 % |
| Positive reward without done | 0 % |

![Pérdida de colisión](collision_loss.png)  
![Pérdida total](total_loss.png)

## Interpretación

El cabezal aprendió parcialmente la noción binaria de colisión, pero no separó obstáculo de límite. La precisión de obstáculos incluso disminuyó ligeramente. El resultado no justificó reemplazar el diagnóstico por una señal binaria.

## Conclusión

La hipótesis quedó parcialmente respaldada para detectar colisiones, pero no para identificar obstáculos. El siguiente paso fue clasificar eventos explícitamente.
