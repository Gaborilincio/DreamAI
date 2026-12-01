# DreamAI — Informe científico de investigación

## 1. Resumen

DreamAI estudia un World Model neuronal para un entorno discreto 8×8 y su uso en planificación predictiva mediante Random Shooting MPC. La investigación evolucionó desde un modelo regresivo entrenado en un mapa estático hasta `V3 Local Event`, que incorpora clasificación discreta de eventos y una ventana espacial local.

El resultado más reciente obtuvo 100 % de éxito en 1.000 episodios independientes, con 0,007 bucles promedio y 0,068 colisiones promedio. El resultado es prometedor, pero está limitado al protocolo y distribución evaluados.

## 2. Introducción y problema

Un agente basado en modelos debe predecir las consecuencias de acciones antes de ejecutarlas. En este proyecto, los errores sobre obstáculos provocaron trayectorias imaginadas imposibles y bucles de planificación. La investigación buscó identificar si el problema provenía de los datos, la representación espacial, los cabezales neuronales o el planner.

## 3. Pregunta e hipótesis

**Pregunta:** ¿Cómo influyen la diversidad de mapas y la representación espacial local en la predicción de dinámicas y en el rendimiento de un planner neuronal?

**Hipótesis:** una representación local centrada en el agente facilita aprender las interacciones inmediatas con obstáculos y mejora la planificación sin modificar las reglas del entorno.

## 4. Marco conceptual

Un World Model aproxima transiciones del entorno. MBRL utiliza ese modelo para planificar, mientras que MPC replanifica desde el estado real y ejecuta solo la primera acción. DreamAI implementa una versión simplificada de esta idea; no implementa completamente Dreamer ni una política aprendida mediante futuros imaginados.

## 5. Arquitectura del sistema

El entorno genera transiciones `(estado, acción, recompensa, siguiente_estado, terminación)`. El Replay Buffer conserva los datos y PyTorch entrena el World Model. Durante inferencia, el planner imagina secuencias y la simulación ejecuta acciones reales.

La versión final usa 68 características globales, nueve características locales, cuatro acciones One-Hot, dos capas ocultas de 128 neuronas y cuatro cabezales: desplazamiento, recompensa, evento y terminación. Tiene 28.427 parámetros entrenables.

## 6. Metodología

Los entrenamientos V2 y posteriores usan 500 mapas, 400 de entrenamiento, 100 de validación, 100 experiencias por mapa, 50 épocas, batch 64, learning rate `0,001`, Adam y semilla 42. La validación se separa por mapas. EXP006 usa 100 mapas independientes y 22.000 transiciones. EXP008 usa 100 mapas independientes y semilla 2028.

## 7. Evolución de modelos

| Versión | Problema | Modificación | Resultado |
|---|---|---|---|
| V1 | Sobreajuste con un mapa | MLP regresiva | Validación total ≈ 2,59 |
| V2 | Baja diversidad | 500 mapas variables | Position Accuracy documentada 81,30 % |
| V3 | Regresión espacial | 5 clases de desplazamiento | Obstáculo 26,99 % |
| V3 Collision | Colisión binaria insuficiente | Cabezal auxiliar | Collision F1 63,20 % |
| V3 Event | Obstáculo y límite mezclados | 4 eventos | Obstacle F1 26,52 % |
| V3 Local Event | Mapa global difícil de interpretar | Ventana local 3×3 | Validación de eventos 100 % |

EXP005, clasificación discreta de recompensas, no fue ejecutado.

## 8. Resultados

### V3 Event

En EXP006 obtuvo 84,25 % de exactitud general de eventos. El F1 de obstáculos fue 26,52 %, frente a 99,68 % para límites y 89,54 % para movimiento.

### V3 Local Event

En validación obtuvo 100 % de exactitud de posición y eventos, 0 % de movimientos incompatibles y 0 % de movimientos hacia casillas ocupadas.

### Ejecución del agente

En EXP008 se obtuvieron 100/100 éxitos. La evaluación final amplió el protocolo a 1.000 mapas independientes:

| Métrica | Resultado |
|---|---:|
| Éxito | 1.000/1.000 |
| Pasos promedio | 6,284 |
| Recompensa promedio | 9,6712 |
| Colisiones promedio | 0,068 |
| Revisitas promedio | 0,095 |
| Bucles promedio | 0,007 |
| Exactitud predictiva | 100 % |
| Latencia promedio | 23,21 ms |

## 9. Discusión

La clasificación discreta por sí sola no resolvió los obstáculos. El diagnóstico mostró que la MLP global confundía con frecuencia obstáculos con movimiento libre. Añadir una ventana local permitió representar directamente la información relevante para la transición inmediata. La mejora se obtuvo sin una CNN y sin cambiar el entorno.

No obstante, los resultados perfectos de un paso y los 1.000 éxitos no garantizan generalización fuera de la distribución de mapas evaluada ni precisión a horizontes largos.

## 10. Limitaciones

- Entorno discreto pequeño y estático.
- Obstáculos sin dinámica temporal.
- No se ejecutó un baseline aleatorio con el mismo protocolo de 1.000 episodios.
- Sin baseline aleatorio ejecutado con el mismo protocolo.
- Posible acumulación de error en horizontes largos.
- Dependencia de una representación local que usa conocimiento estructural del mapa.
- Random Shooting MPC tiene costo computacional y no ofrece garantías de optimalidad.

## 11. Conclusiones

La investigación respalda que la representación de entrada es crítica para aprender interacciones espaciales. V3 Local Event superó el principal fallo observado en V3 Event dentro de las evaluaciones disponibles y permitió una ejecución estable del agente en 1.000 mapas independientes.

La conclusión debe interpretarse como evidencia experimental acotada, no como garantía general de planificación.

## 12. Trabajo futuro

- Ejecutar 1.000 episodios por modelo con mapas compartidos.
- Incorporar un baseline aleatorio.
- Evaluar horizontes 1, 5, 10 y 20.
- Probar Cross-Entropy Method.
- Evaluar arquitecturas convolucionales.
- Añadir incertidumbre predictiva.
- Estudiar modelos probabilísticos y entornos dinámicos.
- Explorar aprendizaje continuo.

## 13. Referencias

1. Ha, D. y Schmidhuber, J. (2018). [World Models](https://arxiv.org/abs/1803.10122).
2. Hafner, D. et al. (2020). [Dream to Control: Learning Behaviors by Latent Imagination](https://arxiv.org/abs/1912.01603).
3. Sutton, R. S. y Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd edition.
4. Rawlings, J. B., Mayne, D. Q. y Diehl, M. (2017). *Model Predictive Control: Theory, Computation, and Design*.
