# EXP002 — Entrenamiento con entornos aleatorios

**Fecha:** 30 de noviembre de 2026  
**Modelo:** World Model V2  
**Estado:** Finalizado  
**Tipo:** Experimento de generalización

## 1. Objetivo

Evaluar si la generación de múltiples mapas aleatorios permite mejorar la capacidad de generalización del World Model frente a transiciones provenientes de entornos no vistos durante el entrenamiento.

## 2. Hipótesis

Un modelo entrenado con experiencias procedentes de múltiples entornos aleatorios debería presentar una menor diferencia entre las pérdidas de entrenamiento y validación que el modelo baseline entrenado con un único mapa estático.

## Variables experimentales

- **Independiente:** diversidad de mapas, objetivos y obstáculos.
- **Dependientes:** pérdidas, exactitud espacial, recompensa y terminación en validación.
- **Controladas:** arquitectura MLP, 50 épocas, batch 64, Adam, learning rate `0,001` y semilla 42.

## 3. Configuración experimental

| Parámetro | Valor |
|---|---|
| Dimensión del entorno | 8 × 8 |
| Cantidad total de mapas | 500 |
| Mapas de entrenamiento | 400 |
| Mapas de validación | 100 |
| Obstáculos por mapa | 8 |
| Experiencias por mapa | 100 |
| Experiencias de entrenamiento | 40.000 |
| Experiencias de validación | 10.000 |
| Arquitectura | MLP |
| Capas ocultas | 2 |
| Neuronas por capa | 128 |
| Parámetros entrenables | 26.372 |
| Épocas | 50 |
| Batch size | 64 |
| Learning rate | 0,001 |
| Optimizador | Adam |
| División de datos | 80/20 por mapas |
| Semilla | 42 |

Los mapas fueron generados aleatoriamente, manteniendo la conectividad del entorno. La selección de experiencias de entrenamiento fue balanceada por tipo de transición, mientras que la validación utilizó una selección sin balanceo artificial.

## 4. Resultados

Los valores siguientes son aproximaciones leídas de los gráficos al final de la época 50.

| Métrica | Entrenamiento final | Validación final |
|---|---:|---:|
| Pérdida total | ≈ 0,15 | ≈ 0,25 |
| MSE de posición | ≈ 0,0018 | ≈ 0,0018 |
| Error de recompensa | ≈ 0,12 | ≈ 0,18 |
| Error de terminación | ≈ 0,00 | ≈ 0,00 |

### Pérdida total

![Pérdida total](total_loss.png)

### Error de posición

![Error de posición](position_loss.png)

### Error de recompensa

![Error de recompensa](reward_loss.png)

### Error de terminación

![Error de terminación](done_loss.png)

## 5. Análisis de resultados

La pérdida total disminuyó rápidamente durante las primeras épocas y se estabilizó en valores bajos. A diferencia de EXP001, las curvas de entrenamiento y validación permanecieron próximas durante prácticamente todo el entrenamiento.

El error de posición terminó cerca de 0,0018 tanto en entrenamiento como en validación. Esta diferencia reducida indica que el modelo aprendió a predecir la posición futura incluso en mapas que no formaron parte del conjunto de entrenamiento.

El error de recompensa alcanzó aproximadamente 0,12 en entrenamiento y 0,18 en validación. Aunque existe una diferencia entre ambos conjuntos, es considerablemente menor que la observada en el experimento baseline.

El error de terminación descendió prácticamente a cero en ambos conjuntos después de las primeras épocas. Esto indica que el modelo pudo aprender la señal de finalización de los episodios en los distintos mapas generados.

En conjunto, los resultados muestran una mejora clara en la generalización y una reducción importante del sobreajuste respecto de EXP001.

## 6. Posibles causas

- Mayor diversidad de posiciones, objetivos y obstáculos.
- Separación de entrenamiento y validación por mapas completos.
- Generación de mapas conectados y transitables.
- Mayor cantidad total de experiencias.
- Balanceo de las clases de transición durante el entrenamiento.
- Menor dependencia del modelo respecto de un mapa específico.

Estas causas deberán aislarse en experimentos posteriores para determinar cuál contribuye en mayor medida a la mejora observada.

## 7. Limitaciones

Los resultados se obtuvieron con una única arquitectura y una única semilla aleatoria. Por lo tanto, no permiten medir la variabilidad del rendimiento entre diferentes inicializaciones.

La validación se realizó sobre mapas aleatorios generados con la misma distribución general que los mapas de entrenamiento. Todavía no se ha probado el comportamiento frente a mapas con una distribución de obstáculos diferente.

Tampoco se ha evaluado todavía la precisión de las predicciones a múltiples pasos ni el rendimiento del modelo dentro de un planificador.

## 8. Conclusión

El entrenamiento con múltiples entornos aleatorios produjo pérdidas de validación cercanas a las de entrenamiento. La predicción de posición y terminación mostró una generalización especialmente estable, mientras que la recompensa presentó un error de validación ligeramente superior.

La hipótesis se considera respaldada: aumentar la diversidad de mapas redujo considerablemente el sobreajuste observado en EXP001 y mejoró la capacidad predictiva del World Model sobre entornos no vistos.

## 9. Próximo experimento

Evaluar el efecto del balanceo de experiencias de forma independiente, comparando un entrenamiento balanceado por tipo de transición con otro basado en una distribución natural de experiencias.

También se deberá medir la precisión de las predicciones a múltiples pasos para determinar si la mejora de un paso se mantiene durante una secuencia de acciones.
