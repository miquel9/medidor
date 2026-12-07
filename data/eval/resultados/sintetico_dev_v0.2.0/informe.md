# Evaluación: sintetico (dev)

Algoritmo v0.2.0 (commit `b6285e3`) · 2026-12-07T20:34:46Z

Errores en mm sobre largo y ancho de cada objeto. *Cobertura ±U*: porcentaje de medidas cuyo valor real cae dentro del intervalo anunciado (k = 2, objetivo ~95 %). *Fallos*: muestras sin referencia detectada o sin el objeto esperado.

## Fotos: resultado global

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Todas | 236 | 136 | 0.58 | 1.48 % | -0.55 | 0.45 | 1.46 | 1.74 | 100 % | 24 |

**Fallos por causa:** referencia no detectada: 120, objeto no encontrado: 16

## Por distancia (cm)

![Error por distancia (cm)](error_por_distance_cm.svg)

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 59 | 31 | 0.29 | 0.77 % | -0.26 | 0.19 | 0.50 | 0.54 | 98 % | 26 |
| 30 | 55 | 29 | 0.44 | 1.17 % | -0.39 | 0.32 | 0.84 | 1.35 | 100 % | 27 |
| 50 | 62 | 31 | 0.77 | 2.00 % | -0.74 | 0.47 | 1.57 | 1.74 | 100 % | 22 |
| 80 | 60 | 45 | 0.96 | 2.31 % | -0.95 | 0.46 | 1.56 | 1.59 | 100 % | 22 |

## Por ángulo (°)

![Error por ángulo (°)](error_por_angle_deg.svg)

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 53 | 20 | 0.66 | 1.71 % | -0.66 | 0.41 | 1.44 | 1.74 | 98 % | 27 |
| 15 | 64 | 30 | 0.50 | 1.28 % | -0.44 | 0.47 | 1.47 | 1.57 | 100 % | 25 |
| 30 | 64 | 31 | 0.57 | 1.46 % | -0.55 | 0.44 | 1.42 | 1.68 | 100 % | 25 |
| 45 | 55 | 55 | — | — | — | — | — | — | — | 20 |

## Por iluminación

![Error por iluminación](error_por_lighting.svg)

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| calida | 83 | 31 | 0.57 | 1.45 % | -0.53 | 0.43 | 1.34 | 1.68 | 99 % | 28 |
| natural | 74 | 27 | 0.60 | 1.54 % | -0.57 | 0.47 | 1.54 | 1.74 | 100 % | 28 |
| poca_luz | 79 | 78 | 0.34 | 0.77 % | -0.34 | 0.19 | 0.46 | 0.48 | 100 % | 18 |

## Por fondo

![Error por fondo](error_por_background.svg)

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| liso_claro | 79 | 44 | 0.62 | 1.43 % | -0.62 | 0.39 | 1.51 | 1.57 | 100 % | 25 |
| liso_oscuro | 72 | 44 | 0.59 | 1.65 % | -0.59 | 0.37 | 1.30 | 1.58 | 100 % | 24 |
| textura | 85 | 48 | 0.54 | 1.42 % | -0.45 | 0.52 | 1.49 | 1.74 | 99 % | 24 |

## Por resolución

![Error por resolución](error_por_resolution.svg)

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| completa | 118 | 65 | 0.42 | 1.10 % | -0.42 | 0.32 | 1.10 | 1.59 | 99 % | 38 |
| reducida | 118 | 71 | 0.76 | 1.91 % | -0.70 | 0.52 | 1.56 | 1.74 | 100 % | 10 |

## Modo en vivo (clips)

Cada fotograma tratado como una foto suelta frente al valor suavizado (mediana temporal) que vería el usuario al congelar.

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fotograma suelto | 90 | 0 | 0.54 | 1.25 % | -0.54 | 0.15 | 0.78 | 1.00 | 100 % | — |
| Mediana del clip | 2 | 0 | 0.57 | 1.34 % | -0.57 | 0.04 | 0.62 | 0.62 | 100 % | 16 |

- Clips: 2; llegan a medida estable: 2.
- Tiempo hasta medida estable: medio 0.17 s, peor 0.17 s.
- Vibración de la medida entre fotogramas (desv. típica del largo): 0.13 mm.
- Velocidad de proceso: 64 fps (resolución de trabajo del modo en vivo).

## Peores casos

| Muestra | Objeto | Dimensión | Real (mm) | Medido (mm) | Error (mm) | ±U (mm) |
|---|---|---|---:|---:|---:|---:|
| liston_100x18_d50_a0_natural_textura_reducida | liston_100x18 | largo | 100.00 | 98.26 | -1.74 | 2.64 |
| liston_100x18_d50_a30_calida_textura_reducida | liston_100x18 | largo | 100.00 | 98.32 | -1.68 | 2.65 |
| liston_100x18_d50_a30_natural_textura_reducida | liston_100x18 | largo | 100.00 | 98.34 | -1.66 | 2.65 |
| pieza_45x45_d80_a0_natural_textura_completa | pieza_45x45 | ancho | 45.00 | 43.41 | -1.59 | 1.85 |
| bloque_60x30_d50_a30_natural_liso_oscuro_reducida | bloque_60x30 | largo | 60.00 | 58.42 | -1.58 | 2.40 |
| pieza_45x45_d80_a15_natural_liso_claro_reducida | pieza_45x45 | ancho | 45.00 | 43.43 | -1.57 | 3.95 |
| pieza_45x45_d80_a15_calida_liso_claro_reducida | pieza_45x45 | ancho | 45.00 | 43.45 | -1.55 | 3.77 |
| pieza_45x45_d80_a0_natural_liso_claro_reducida | pieza_45x45 | ancho | 45.00 | 43.49 | -1.51 | 3.79 |
| pieza_45x45_d80_a30_calida_textura_completa | pieza_45x45 | ancho | 45.00 | 43.57 | -1.43 | 1.92 |
| bloque_60x30_d50_a15_calida_liso_oscuro_reducida | bloque_60x30 | largo | 60.00 | 58.62 | -1.38 | 2.45 |

## Muestras fallidas

- `bloque_60x30_d20_a0_poca_luz_liso_claro_completa`: referencia no detectada
- `liston_100x18_d20_a0_poca_luz_liso_oscuro_completa`: referencia no detectada
- `pieza_45x45_d20_a0_poca_luz_textura_completa`: referencia no detectada
- `liston_100x18_d20_a0_poca_luz_textura_reducida`: referencia no detectada
- `bloque_60x30_d20_a15_poca_luz_liso_claro_completa`: referencia no detectada
- `pieza_45x45_d20_a15_poca_luz_liso_claro_reducida`: referencia no detectada
- `liston_100x18_d20_a15_poca_luz_liso_oscuro_completa`: referencia no detectada
- `bloque_60x30_d20_a15_poca_luz_liso_oscuro_reducida`: referencia no detectada
- `pieza_45x45_d20_a15_poca_luz_textura_completa`: referencia no detectada
- `liston_100x18_d20_a15_poca_luz_textura_reducida`: referencia no detectada
- `bloque_60x30_d20_a30_poca_luz_liso_claro_completa`: referencia no detectada
- `pieza_45x45_d20_a30_poca_luz_liso_claro_reducida`: referencia no detectada
- `liston_100x18_d20_a30_poca_luz_liso_oscuro_completa`: referencia no detectada
- `bloque_60x30_d20_a30_poca_luz_liso_oscuro_reducida`: referencia no detectada
- `pieza_45x45_d20_a30_poca_luz_textura_completa`: referencia no detectada
- `liston_100x18_d20_a30_poca_luz_textura_reducida`: referencia no detectada
- `bloque_60x30_d20_a45_natural_liso_claro_completa`: referencia no detectada
- `pieza_45x45_d20_a45_natural_liso_claro_reducida`: objeto no encontrado
- `liston_100x18_d20_a45_natural_liso_oscuro_completa`: referencia no detectada
- `pieza_45x45_d20_a45_natural_textura_completa`: objeto no encontrado
- `liston_100x18_d20_a45_natural_textura_reducida`: referencia no detectada
- `bloque_60x30_d20_a45_calida_liso_claro_completa`: referencia no detectada
- `liston_100x18_d20_a45_calida_liso_oscuro_completa`: referencia no detectada
- `bloque_60x30_d20_a45_calida_liso_oscuro_reducida`: referencia no detectada
- `pieza_45x45_d20_a45_calida_textura_completa`: objeto no encontrado
- `liston_100x18_d20_a45_calida_textura_reducida`: referencia no detectada
- `pieza_45x45_d20_a45_poca_luz_liso_claro_reducida`: referencia no detectada
- `liston_100x18_d20_a45_poca_luz_liso_oscuro_completa`: referencia no detectada
- `bloque_60x30_d20_a45_poca_luz_liso_oscuro_reducida`: referencia no detectada
- `pieza_45x45_d20_a45_poca_luz_textura_completa`: objeto no encontrado
- `liston_100x18_d20_a45_poca_luz_textura_reducida`: referencia no detectada
- `liston_100x18_d30_a0_poca_luz_liso_oscuro_completa`: referencia no detectada
- `bloque_60x30_d30_a0_poca_luz_liso_oscuro_reducida`: referencia no detectada
- `pieza_45x45_d30_a0_poca_luz_textura_completa`: referencia no detectada
- `liston_100x18_d30_a0_poca_luz_textura_reducida`: referencia no detectada
- `bloque_60x30_d30_a15_poca_luz_liso_claro_completa`: referencia no detectada
- `pieza_45x45_d30_a15_poca_luz_liso_claro_reducida`: referencia no detectada
- `liston_100x18_d30_a15_poca_luz_liso_oscuro_completa`: referencia no detectada
- `bloque_60x30_d30_a15_poca_luz_liso_oscuro_reducida`: referencia no detectada
- `pieza_45x45_d30_a15_poca_luz_textura_completa`: referencia no detectada
- … y 96 más (ver `medidas.csv` / `resumen.json`).
