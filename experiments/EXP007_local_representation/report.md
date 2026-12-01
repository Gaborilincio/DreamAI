# EXP007 — Representación espacial local (V3 Local Event)

## Contexto y problema

V3 Event presentó F1 de obstáculos de 26,52 % en EXP006. La MLP recibía el mapa global aplanado y debía descubrir relaciones espaciales locales por sí misma.

## Objetivo e hipótesis

Evaluar si una ventana `3×3` centrada en el agente mejora la detección de obstáculos sin introducir una arquitectura convolucional.

La hipótesis fue que una representación local facilita aprender la dinámica inmediata independientemente de la ubicación absoluta del agente.

## Variables

- **Independiente:** nueve características locales de obstáculos y límites.
- **Dependientes:** exactitud de movimiento y eventos, colisiones, planificación y éxito.
- **Controladas:** MLP, 128→128, 500 mapas, 400/100, 50 épocas, batch 64, Adam, learning rate `0,001`, semilla 42.

## Arquitectura

La entrada global tiene 68 características. El modelo añade una ventana `3×3` con 9 valores: presencia de obstáculos y límites fuera del mapa. La entrada interna queda en 77 características, más 4 acciones One-Hot. Los cabezales son movimiento de 5 clases, recompensa continua, evento de 4 clases y terminación binaria.

Parámetros entrenables: **28.427**.

## Resultados de validación

| Métrica | Resultado |
|---|---:|
| Position Accuracy | 100 % |
| Movement Accuracy | 100 % |
| Valid Movement Accuracy | 100 % |
| Obstacle Accuracy | 100 % |
| Boundary Accuracy | 100 % |
| Action incompatible rate | 0 % |
| Movement to occupied rate | 0 % |
| Validation Loss | 0,007652 |
| Mejor época | 36 |

![Pérdida total](total_loss.png)  
![Pérdida de posición](position_loss.png)  
![Obstáculos por posición](obstacle_accuracy_by_position.png)  
![Matriz de desplazamientos](movement_confusion_matrix.png)

## Evaluación del agente

EXP008 evaluó el modelo en 100 mapas independientes con el mismo planner: horizonte 10, 1.024 futuros, `gamma=0,99`, clipping, penalizaciones, warm start y consistencia de objetivo.

| Métrica | Resultado |
|---|---:|
| Tasa de éxito | 100 % (100/100) |
| Pasos promedio | 6,48 |
| Recompensa promedio | 9,6975 |
| Colisiones promedio | 0,03 |
| Revisitas promedio | 0,04 |
| Bucles promedio | 0 |
| Exactitud predictiva | 100 % |
| Latencia promedio | 20,65 ms |

## Análisis y conclusión

La representación local mejoró de forma marcada las métricas de eventos frente a V3 Event y coincidió con una ejecución estable en 100 episodios independientes. Los resultados apoyan la hipótesis, aunque no prueban que la mejora se mantenga en otras distribuciones de mapas o en horizontes largos.

La mejora se obtuvo aumentando la información espacial de entrada, no mediante una CNN ni una modificación de las reglas del entorno.

## Limitaciones

La evaluación automatizada contiene 100 episodios, no 1.000. No existe todavía un baseline aleatorio ejecutado con el mismo conjunto de mapas. La métrica depende de la configuración actual del planner y la representación local utiliza conocimiento estructural del mapa.

## Archivos

- [Resultados de entrenamiento](results.json)
- [Evaluación headless](../EXP008_agent_evaluation/results_v3_local_event.json)
- [Episodios](../EXP008_agent_evaluation/episodes_v3_local_event.csv)
