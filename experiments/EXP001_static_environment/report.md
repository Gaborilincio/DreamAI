# EXP001 — Entrenamiento con entorno estático

**Fecha:** 30 de noviembre de 2026  
**Modelo:** World Model V1  
**Estado:** Finalizado  
**Tipo:** Experimento baseline

## 1. Objetivo

Evaluar la capacidad inicial de una red neuronal multicapa para aprender las dinámicas de un entorno estático mediante experiencias generadas artificialmente.

## 2. Hipótesis

Una red neuronal multicapa puede aprender a predecir la posición futura del agente, la recompensa y la terminación de un episodio a partir de experiencias obtenidas en un entorno estático.

Esta hipótesis se establece retrospectivamente para documentar el entrenamiento inicial.

## Variables experimentales

- **Independiente:** entrenamiento sobre un único mapa estático.
- **Dependientes:** pérdidas de entrenamiento y validación, posición y generalización.
- **Controladas:** mapa 8×8, arquitectura MLP, 50 épocas, batch 64, Adam, learning rate `0,001` y semilla 42.

## 3. Configuración experimental

| Parámetro | Valor |
|---|---|
| Dimensión del entorno | 8 × 8 |
| Cantidad de mapas | 1 |
| Obstáculos | 8 |
| Experiencias | 20.000 |
| Transiciones únicas posibles | 220 |
| Arquitectura | MLP |
| Capas ocultas | 2 |
| Neuronas por capa | 128 |
| Parámetros entrenables | 26.372 |
| Épocas | 50 |
| Batch size | 64 |
| Learning rate | 0,001 |
| Optimizador | Adam |
| División de datos | 80/20 por grupos de transiciones |
| Semilla | 42 |

## 4. Resultados

Los valores siguientes son aproximaciones leídas de los gráficos al final de la época 50.

| Métrica | Entrenamiento final | Validación final |
|---|---:|---:|
| Pérdida total | ≈ 0,02 | ≈ 2,59 |
| MSE de posición | ≈ 0,0009 | ≈ 0,0023 |
| Error de recompensa | ≈ 0,02 | ≈ 2,36 |
| Error de terminación | ≈ 0,00 | ≈ 0,21 |

### Pérdida total

![Pérdida total](total_loss.png)

### Error de posición

![Error de posición](position_loss.png)

### Error de recompensa

![Error de recompensa](reward_loss.png)

### Error de terminación

![Error de terminación](done_loss.png)

## 5. Análisis de resultados

La pérdida total de entrenamiento disminuyó desde aproximadamente 1,18 hasta 0,02. En contraste, la pérdida de validación se mantuvo elevada y terminó cerca de 2,59.

El error de posición presentó el mejor comportamiento: alcanzó aproximadamente 0,0009 en entrenamiento y 0,0023 en validación. Esto indica que la red aprendió razonablemente la dinámica espacial del entorno.

El error de recompensa siguió una tendencia similar a la pérdida total, con un valor final cercano a 0,02 en entrenamiento y 2,36 en validación. El error de terminación llegó prácticamente a cero en entrenamiento, pero aumentó progresivamente en validación hasta aproximadamente 0,21.

En conjunto, los gráficos muestran una separación clara entre entrenamiento y validación, consistente con un problema de sobreajuste.

## 6. Posibles causas

- Escasa diversidad de experiencias.
- Utilización de un único entorno estático.
- Repetición de transiciones durante el entrenamiento.
- Desbalance entre movimientos normales, colisiones y llegadas al objetivo.
- Complejidad de la arquitectura en relación con la cantidad de transiciones únicas.
- Posible ausencia de determinadas transiciones relevantes en el conjunto de entrenamiento.

Estas causas constituyen hipótesis explicativas que deberán comprobarse mediante experimentos posteriores.

## 7. Limitaciones

El modelo fue entrenado y validado utilizando un único mapa. Por lo tanto, los resultados no permiten establecer su capacidad de generalización frente a mapas desconocidos.

Tampoco se ha evaluado todavía la precisión de las predicciones a múltiples pasos.

## 8. Conclusión

El modelo redujo considerablemente los errores sobre las experiencias de entrenamiento, especialmente en la predicción de posición, recompensa y terminación. Sin embargo, la validación mantuvo errores sustancialmente mayores, principalmente en la pérdida total y la recompensa.

La hipótesis inicial se considera parcialmente respaldada: la red aprendió las transiciones de entrenamiento, pero no demostró una capacidad predictiva suficientemente robusta sobre transiciones no utilizadas durante el aprendizaje.

## 9. Próximo experimento

Incrementar la diversidad de las experiencias mediante la generación de múltiples mapas con obstáculos y objetivos variables.

Se buscará comprobar si esta modificación permite reducir el sobreajuste y mejorar la capacidad de generalización del modelo.
