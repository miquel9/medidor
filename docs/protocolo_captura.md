# Protocolo de captura del dataset de evaluación (Fase 6)

Objetivo: medir el error del medidor **de forma sistemática** con fotos y clips reales, en
condiciones controladas, para poder compararlo entre versiones del algoritmo.

## 1. Objetos de prueba

Elige **5–10 objetos planos o casi planos** con bordes definidos, de tamaños variados
(de ~2 cm a ~20 cm), por ejemplo: pila AA, goma de borrar, calculadora, mando, libro
pequeño, regla, posavasos, tarjeta de visita.

Para cada objeto:

1. Mide **largo y ancho con un calibre digital, 3 veces cada uno** (cerrando y volviendo a
   abrir el calibre). Apunta las tres lecturas: la media es la verdad y la dispersión dice
   cuánto fiarse de ella (si varían más de 0,1 mm, vuelve a medir).
2. Mide siempre en el mismo sitio que verá la cámara (el contorno visto desde arriba).
3. Dale un id corto sin espacios (`pila_aa`, `goma`, `mando_tv`).

## 2. Variables y niveles

| Variable | Niveles | Cómo conseguirlo |
|---|---|---|
| Distancia | 20, 30, 50, 80 cm | Cinta métrica desde la lente al centro de la escena |
| Ángulo respecto a la vertical | 0°, 15°, 30°, 45° | App de nivel/inclinómetro del móvil |
| Iluminación | `natural`, `calida`, `poca_luz` | Ventana de día · bombilla cálida · luz tenue de noche |
| Fondo | `liso_claro`, `liso_oscuro`, `textura` | Folio/mesa blanca · tela oscura · madera o mantel |
| Resolución | `completa`, `reducida` | Foto normal · la misma reducida a la mitad (lo hace el script si hace falta) |

No hace falta el factorial completo (288 combinaciones). Recomendado: una **captura
nominal** (30 cm, 0°, natural, liso claro) y **variar un factor cada vez**, más unas
cuantas combinaciones "difíciles" (45° + poca luz, 80 cm + textura). Con 6 objetos ×
~12 condiciones ya hay ~70 fotos.

## 3. Cómo hacer cada foto

- La **referencia** (por defecto la tarjeta ID-1) y el objeto, **en la misma superficie**,
  separados al menos 1 cm, enteros dentro del encuadre y sin tocar el borde.
- Sin dedos ni sombras duras encima del objeto o de la tarjeta.
- Bloquea enfoque y exposición si la app de cámara lo permite (toque largo).
- Sin zoom digital y sin modo retrato/HDR agresivo; usa la cámara principal.
- Nombra la foto siguiendo esta convención (permite rellenar el manifiesto solo):

  ```
  <objeto>_<referencia>_d<cm>_a<grados>_<luz>_<fondo>.jpg
  pila_aa_card_id1_d30_a15_natural_liso_claro.jpg
  ```

  Si renombrar en el móvil es incómodo, apunta en una libreta la condición de cada foto
  y complétalo luego en el manifiesto.

## 4. Clips para el modo en vivo

Graba **clips de 5–10 s** de algunas de las mismas escenas (al menos: nominal, 30° y
50 cm) **con un solo objeto** junto a la referencia, sujetando el móvil con la mano como
lo haría un usuario. Sirven para medir:

- la **vibración** de la medida entre fotogramas,
- el **tiempo hasta medida estable**,
- y comparar el error de **un fotograma suelto** con el de la **mediana del clip**.

## 5. Organización y manifiesto

```
data/eval/real/
├── manifest.yaml        ← se versiona en git (verdad de calibre + condiciones)
├── fotos/…jpg           ← no se versiona (pesado y privado: copia de seguridad aparte)
└── clips/…mp4
```

```bash
uv run medidor eval plantilla data/eval/real > data/eval/real/manifest.yaml
# completa los TODO (objetos, lecturas del calibre, condiciones no deducidas del nombre)
uv run medidor eval validar data/eval/real/manifest.yaml
```

Si en una foto aparecen varios objetos de tamaño parecido, añade `center_px: [x, y]`
(posición aproximada en píxeles) a cada objeto de esa muestra para que la evaluación
sepa cuál es cuál.

## 6. Desarrollo y test final

Cada muestra cae en **desarrollo** (~80 %) o **test** (~20 %) por un hash de su id: el
reparto es estable aunque añadas fotos. Trabaja y ajusta el algoritmo **solo con
desarrollo**; el test se evalúa una única vez al final (`--split test --final`) para
tener una cifra honesta, no ajustada a esas fotos.

```bash
uv run medidor eval ejecutar data/eval/real/manifest.yaml            # desarrollo
uv run medidor eval comparar data/eval/resultados/real_dev_v0.3.0 data/eval/resultados/real_dev_v0.4.0
```

## 7. Privacidad

Las tarjetas bancarias y el DNI muestran datos personales: usa el **reverso**, tápalos
con un papel del mismo tamaño o usa una tarjeta sin datos (de fidelización, de hotel).
Las fotos no se suben al repositorio.
