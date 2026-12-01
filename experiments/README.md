# Registro experimental de DreamAI

## Pregunta de investigación

¿Cómo afectan la diversidad de entornos y la representación espacial del estado a la capacidad de un World Model para predecir dinámicas y permitir planificación predictiva?

## Hipótesis general

Una representación suficientemente informativa de la estructura local del entorno debería reducir los errores de predicción de obstáculos y mejorar la ejecución del planner sin modificar las reglas reales del entorno.

## Cronología

| ID | Experimento | Estado | Informe |
|---|---|---|---|
| EXP001 | Entorno estático, World Model V1 | Finalizado | [report](EXP001_static_environment/report.md) |
| EXP002 | Entornos aleatorios, World Model V2 | Finalizado | [report](EXP002_random_environment/report.md) |
| EXP003 | Optimización del planner | Parcial / registros heterogéneos | [report](EXP003_planning_optimization/report.md) |
| EXP004 | Desplazamientos discretos, V3 | Finalizado | [report](EXP004_discrete_dynamics/report.md) |
| EXP004-C | Cabezal binario de colisión | Finalizado | [report](EXP004_collision_model/report.md) |
| EXP006 | Diagnóstico independiente de V3 Event | Finalizado | [report](EXP006_model_diagnostics/report.md) |
| EXP007 | Representación local 3×3, V3 Local Event | Finalizado | [report](EXP007_local_representation/report.md) |
| EXP008 | Evaluación headless del agente | Finalizado, 100 episodios | [report](EXP008_agent_evaluation/report.md) |
| Final | Evaluación final V3 Local Event | Finalizado, 1.000 episodios | [report](final_evaluation/report.md) |
| EXP005 | Recompensas discretas | No ejecutado | — |

EXP005 no fue ejecutado y no se inventaron resultados para él.

## Metodología común

Los modelos aprenden mediante aprendizaje supervisado sobre transiciones generadas por `Environment`. El estado contiene posiciones normalizadas, objetivo y mapa de obstáculos. El planner utiliza Random Shooting MPC y ejecuta solamente la primera acción de la secuencia elegida.

Los entrenamientos principales usan 500 mapas, 400 para entrenamiento, 100 para validación, 100 experiencias por mapa, 50 épocas, batch 64, learning rate `0,001`, Adam y semilla `42`. EXP008 usa 100 mapas independientes con semilla `2028`.

## Resultados principales

| Modelo | Resultado confirmado |
|---|---|
| V1 | Sobreajuste; validación total aproximada 2,59 |
| V2 | Position Accuracy documentada: 81,30 % |
| V3 | Obstacle Accuracy: 26,99 % |
| V3 Collision | Collision F1: 63,20 %; obstacle accuracy: 26,08 % |
| V3 Event | Obstacle F1: 26,52 % en diagnóstico independiente |
| V3 Local Event | 100 % de eventos en validación y 100/100 éxitos en EXP008 |

## Limitaciones de los datos

Los registros de EXP003 mezclan distintas ejecuciones, configuraciones y modelos, y contienen duplicados de episodios abortados. No deben usarse como comparación controlada entre arquitecturas. EXP008 sí tiene un archivo separado por modelo y una configuración reproducible, pero solo contiene 100 episodios.

## Enlaces

- [Informe científico general](../docs/research_report.md)
- [Diagnóstico de transiciones EXP006](EXP006_model_diagnostics/results.json)
- [Evaluación headless EXP008](EXP008_agent_evaluation/results_v3_local_event.json)
- [Evaluación final de 1.000 episodios](final_evaluation/results.json)
