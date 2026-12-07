# 📏 Medidor

> Aplicación **Android** (Flutter) que mide objetos **en directo con la cámara del móvil** (o a partir de una foto) usando como referencia objetos cotidianos de **tamaño normalizado** (tarjetas, monedas, billetes, folios, etc.), con estimación de incertidumbre y fusión de varias referencias. El núcleo de visión se desarrolla y valida en **Python** y se ejecuta **en local, en el móvil**.

## Estado

Fases 0–6 completadas: catálogo validado, detección clásica de referencias, geometría y calibración, el **MVP extremo a extremo** con CLI y **prototipo de medida en vivo**, y la **evaluación sistemática** (`medidor eval`) con un dataset sintético de 288 fotos + clips: error medio **0,35 mm**, 99,6 % de fotos medidas hasta 80 cm y 45° ([informe](data/eval/resultados/sintetico_dev_v0.3.0/informe.md)). Falta capturar el dataset real ([protocolo](docs/protocolo_captura.md)). Siguiente: Fase 7 (reconocimiento con ML).

## Uso rápido

```bash
uv sync                                   # instala el entorno
uv run medidor referencias                # lista el catálogo
uv run medidor medir foto.jpg --ref card_id1 -o foto_medida.jpg
uv run medidor medir foto.jpg --ref coin_eur_2 --json
uv run medidor medir foto.jpg --roi 820,400,300,200   # marca la zona del objeto (GrabCut)
```

Coloca la referencia (por defecto una tarjeta ID-1: bancaria, DNI, carnet) **en el mismo plano** que el objeto. La salida es siempre `valor ± incertidumbre` (k = 2, ~95 %).

### En directo con la cámara

```bash
uv run medidor vivo --camara 0                                   # webcam
uv run medidor vivo --camara http://192.168.1.40:8080/video      # cámara del móvil por wifi
```

Para usar el móvil, instala una app que publique la cámara como vídeo en la red local (p. ej. *IP Webcam* o *DroidCam*) y pasa su URL. Teclas: `espacio` congelar, `s` guardar (imagen + JSON en `capturas/`), `r` reiniciar seguimiento, `q` salir.

### Evaluar la precisión

```bash
uv run medidor eval sintetico                                     # genera el dataset sintético
uv run medidor eval ejecutar data/eval/sintetico/manifest.yaml    # informe en data/eval/resultados/
uv run medidor eval plantilla data/eval/real > data/eval/real/manifest.yaml   # tus fotos
uv run medidor eval validar data/eval/real/manifest.yaml
uv run medidor eval comparar <informe_antes> <informe_despues>
```

### Desde Python

```python
from medidor.calibration import load_image_bgr
from medidor.catalog import load_catalog
from medidor.pipeline import measure_image

result = measure_image(
    load_image_bgr("foto.jpg"), load_catalog().references, reference_id="card_id1"
)
for obj in result.objects:
    print(obj.length, obj.width)  # p. ej. "60.1 ± 0.6 mm"
```

`measure_image` es el **contrato del núcleo**: una función pura por fotograma (también acepta el plano Y en gris de la cámara), que es la que la app móvil debe reproducir.

## Desarrollo

```bash
uv run pytest            # tests
uv run ruff check . && uv run ruff format --check . && uv run mypy src tests
```

Consulta [ROADMAP.md](ROADMAP.md) para el plan completo por fases y [docs/vision.md](docs/vision.md) para la definición de alcance, métricas de éxito, convenciones y política del catálogo de la Fase 0.

## Estructura del repositorio

- `catalog/`: catálogo de referencias normalizadas en YAML (datos, no código).
- `src/medidor/`: núcleo de visión, geometría, calibración, segmentación, medidas, modo en vivo y CLI en Python.
- `native/`: núcleo C++ (si se decide en la Fase 11).
- `app/`: aplicación Flutter (Android) + SQLite.
- `data/`: datasets (`raw/`, `annotated/`, `eval/`).
- `notebooks/`: experimentos y análisis de error.
- `tests/`: suite de tests (`pytest`).
- `docs/`: documentación técnica y de diseño.
- `scripts/`: utilidades y scripts auxiliares.
