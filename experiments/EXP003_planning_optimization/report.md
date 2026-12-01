# EXP003 — Optimización del planificador

## Identificación y contexto

EXP003 incorporó optimizaciones al Random Shooting MPC después de observar bucles y trayectorias imaginadas que atravesaban obstáculos con V2. El registro disponible en `episodes.csv` contiene ejecuciones de varias configuraciones y modelos.

## Objetivo e hipótesis

El objetivo fue reducir revisitas y bucles mediante Reward Clipping, penalizaciones de visitas y ciclos, Warm Start, Goal Consistency y Collision Penalty. La hipótesis era que estas restricciones estabilizarían la selección de acciones sin modificar el entorno.

Las hipótesis son retrospectivas respecto de las observaciones de la simulación.

## Variables

- **Independientes:** clipping, penalización de visitas, penalización de ciclos, warm start y consistencia de objetivo.
- **Dependientes:** éxito, recompensa, colisiones, revisitas, bucles, exactitud predictiva y latencia.
- **Controladas:** horizonte 10, 1.024 futuros, `gamma=0,99`, entorno 8×8 y reglas de recompensa.

## Metodología y configuración

El planner genera secuencias aleatorias, imagina sus consecuencias mediante el World Model y ejecuta la primera acción. La simulación registra episodios en [episodes.csv](episodes.csv).

## Resultados

El archivo no contiene una columna de versión del modelo ni separa todas las configuraciones con un identificador experimental. Además, existen filas duplicadas y episodios abortados. Por tanto, no es válido presentar una tasa agregada como comparación científica controlada.

Sí se observaron episodios exitosos y episodios con bucles severos en distintas ejecuciones. Estas observaciones motivaron EXP006 y EXP007.

## Análisis y limitaciones

Las penalizaciones del planner no corrigieron de forma fiable los errores del World Model cuando este imaginaba movimientos a través de obstáculos. La separación entre error del modelo y efecto del planner no quedó controlada en este registro.

## Conclusión

EXP003 fue útil como diagnóstico de ingeniería, pero no constituye una comparación experimental limpia. Se requiere registrar la versión del modelo, configuración completa y un identificador único por ejecución antes de extraer conclusiones cuantitativas.

## Siguiente experimento

Diagnosticar los cabezales del World Model (EXP006) y mejorar la representación espacial (EXP007).
