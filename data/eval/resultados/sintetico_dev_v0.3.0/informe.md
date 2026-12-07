# Evaluación: sintetico (dev)

Algoritmo v0.3.0 (commit `b54b07a`) · 2026-12-07T20:39:28Z

Errores en mm sobre largo y ancho de cada objeto. *Cobertura ±U*: porcentaje de medidas cuyo valor real cae dentro del intervalo anunciado (k = 2, objetivo ~95 %). *Fallos*: muestras sin referencia detectada o sin el objeto esperado.

## Fotos: resultado global

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Todas | 236 | 1 | 0.35 | 0.87 % | 0.25 | 0.49 | 1.07 | 3.42 | 99 % | 48 |

**Fallos por causa:** referencia no detectada: 1

## Por distancia (cm)

![Error por distancia (cm)](error_por_distance_cm.svg)

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 59 | 0 | 0.15 | 0.39 % | 0.12 | 0.17 | 0.45 | 0.70 | 100 % | 58 |
| 30 | 55 | 0 | 0.28 | 0.67 % | 0.21 | 0.33 | 0.80 | 1.40 | 99 % | 47 |
| 50 | 62 | 0 | 0.38 | 0.94 % | 0.24 | 0.46 | 1.07 | 2.11 | 98 % | 40 |
| 80 | 60 | 1 | 0.60 | 1.45 % | 0.44 | 0.76 | 1.83 | 3.42 | 99 % | 48 |

## Por ángulo (°)

![Error por ángulo (°)](error_por_angle_deg.svg)

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 53 | 0 | 0.32 | 0.76 % | 0.28 | 0.37 | 1.11 | 1.40 | 98 % | 49 |
| 15 | 64 | 1 | 0.30 | 0.71 % | 0.23 | 0.35 | 0.92 | 1.45 | 100 % | 49 |
| 30 | 64 | 0 | 0.34 | 0.84 % | 0.25 | 0.51 | 0.98 | 3.28 | 100 % | 49 |
| 45 | 55 | 0 | 0.47 | 1.19 % | 0.27 | 0.69 | 1.52 | 3.42 | 98 % | 45 |

## Por iluminación

![Error por iluminación](error_por_lighting.svg)

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| calida | 83 | 0 | 0.35 | 0.84 % | 0.22 | 0.53 | 1.01 | 3.42 | 100 % | 50 |
| natural | 74 | 0 | 0.31 | 0.81 % | 0.26 | 0.41 | 0.90 | 2.89 | 99 % | 47 |
| poca_luz | 79 | 1 | 0.40 | 0.95 % | 0.28 | 0.53 | 1.22 | 3.28 | 98 % | 48 |

## Por fondo

![Error por fondo](error_por_background.svg)

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| liso_claro | 79 | 0 | 0.25 | 0.60 % | 0.19 | 0.31 | 0.70 | 1.81 | 100 % | 48 |
| liso_oscuro | 72 | 0 | 0.31 | 0.79 % | 0.24 | 0.41 | 1.04 | 2.49 | 99 % | 49 |
| textura | 85 | 1 | 0.49 | 1.19 % | 0.33 | 0.67 | 1.37 | 3.42 | 99 % | 47 |

## Por resolución

![Error por resolución](error_por_resolution.svg)

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| completa | 118 | 0 | 0.29 | 0.70 % | 0.22 | 0.35 | 0.80 | 2.49 | 98 % | 75 |
| reducida | 118 | 1 | 0.42 | 1.04 % | 0.29 | 0.60 | 1.33 | 3.42 | 100 % | 21 |

## Modo en vivo (clips)

Cada fotograma tratado como una foto suelta frente al valor suavizado (mediana temporal) que vería el usuario al congelar.

| Grupo | Muestras | Fallos | MAE (mm) | Error rel. | Sesgo (mm) | Desv. (mm) | P95 (mm) | Máx. (mm) | Cobertura ±U | Tiempo (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fotograma suelto | 90 | 0 | 0.18 | 0.41 % | 0.15 | 0.16 | 0.45 | 0.66 | 100 % | — |
| Mediana del clip | 2 | 0 | 0.12 | 0.27 % | 0.12 | 0.04 | 0.16 | 0.16 | 100 % | 30 |

- Clips: 2; llegan a medida estable: 2.
- Tiempo hasta medida estable: medio 0.17 s, peor 0.17 s.
- Vibración de la medida entre fotogramas (desv. típica del largo): 0.13 mm.
- Velocidad de proceso: 34 fps (resolución de trabajo del modo en vivo).

## Peores casos

| Muestra | Objeto | Dimensión | Real (mm) | Medido (mm) | Error (mm) | ±U (mm) |
|---|---|---|---:|---:|---:|---:|
| liston_100x18_d80_a45_calida_textura_reducida | liston_100x18 | largo | 100.00 | 96.58 | -3.42 | 4.31 |
| liston_100x18_d80_a30_poca_luz_textura_reducida | liston_100x18 | largo | 100.00 | 103.28 | +3.28 | 4.54 |
| liston_100x18_d80_a30_calida_textura_reducida | liston_100x18 | largo | 100.00 | 103.00 | +3.00 | 4.40 |
| liston_100x18_d80_a45_natural_textura_reducida | liston_100x18 | largo | 100.00 | 102.89 | +2.89 | 4.50 |
| liston_100x18_d80_a45_poca_luz_liso_oscuro_completa | liston_100x18 | largo | 100.00 | 102.49 | +2.49 | 2.33 |
| liston_100x18_d50_a45_calida_textura_reducida | liston_100x18 | largo | 100.00 | 97.89 | -2.11 | 2.67 |
| pieza_45x45_d80_a45_calida_liso_claro_reducida | pieza_45x45 | largo | 45.00 | 46.81 | +1.81 | 5.29 |
| bloque_60x30_d50_a15_poca_luz_liso_oscuro_reducida | bloque_60x30 | largo | 60.00 | 61.45 | +1.45 | 2.47 |
| liston_100x18_d50_a0_poca_luz_textura_reducida | liston_100x18 | largo | 100.00 | 101.40 | +1.40 | 2.70 |
| liston_100x18_d30_a30_natural_textura_reducida | liston_100x18 | largo | 100.00 | 101.40 | +1.40 | 1.62 |

## Muestras fallidas

- `liston_100x18_d80_a15_poca_luz_textura_reducida`: referencia no detectada
