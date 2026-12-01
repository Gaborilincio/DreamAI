# EXP006 — Diagnóstico independiente del World Model V3 Event

## Contexto y objetivo

EXP006 verificó si los bucles del planner provenían de errores del modelo o de inconsistencias entre sus cabezales. Se utilizaron 100 mapas independientes y todas las combinaciones válidas de posición y acción.

## Variables

- **Independiente:** transición evaluada en mapas independientes.
- **Dependientes:** clasificación de eventos, desplazamiento, ocupación, compatibilidad y contradicciones.
- **Controladas:** checkpoint V3 Event, semilla 2027, entorno 8×8 y reglas de `environment.py`.

## Resultados

| Métrica | Resultado |
|---|---:|
| Transiciones | 22.000 |
| Exactitud de eventos | 84,25 % |
| Obstacle Precision | 27,45 % |
| Obstacle Recall | 25,66 % |
| Obstacle F1 | 26,52 % |
| Colisión predicha con desplazamiento | 5,44 % |
| Movimiento hacia casilla ocupada | 10,34 % |
| Acción incompatible | 12,55 % |
| Contradicciones | 13,90 % |

![Eventos](event_confusion_matrix.png)  
![Desplazamientos](movement_confusion_matrix.png)

## Interpretación

El diagnóstico confirmó que V3 Event no representaba suficientemente la estructura local de los obstáculos. La evidencia apoyó modificar la entrada, no las reglas del entorno ni los pesos existentes.

## Conclusión

Los bucles tenían una causa predictiva demostrable: muchas acciones imaginadas atravesaban obstáculos. EXP006 motivó EXP007.
