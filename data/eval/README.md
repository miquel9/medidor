# Datos de evaluación

| Carpeta | Contenido | ¿En git? |
|---|---|---|
| `sintetico/` | Dataset sintético renderizado con un modelo de cámara (`medidor eval sintetico`) | No: se regenera igual con la misma semilla |
| `real/` | Fotos y clips propios + `manifest.yaml` con la verdad de calibre | Solo el `manifest.yaml` |
| `resultados/<dataset>_<split>_v<versión>/` | `informe.md`, gráficas SVG, `medidas.csv`, `resumen.json` | Sí: historial de precisión por versión |

El protocolo de captura está en [docs/protocolo_captura.md](../../docs/protocolo_captura.md).

```bash
uv run medidor eval sintetico                                  # ~2 min, 288 fotos + 3 clips
uv run medidor eval ejecutar data/eval/sintetico/manifest.yaml
uv run medidor eval comparar data/eval/resultados/sintetico_dev_v0.2.0 data/eval/resultados/sintetico_dev_v0.3.0
```

El dataset sintético **no sustituye** a las fotos reales (no tiene distorsión de lente,
reflejos, esquinas redondeadas de la tarjeta ni desenfoque de movimiento), pero permite
evaluar toda la cadena y detectar regresiones entre versiones.
