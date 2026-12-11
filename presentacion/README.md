# Presentación final

`index.html` es toda la presentación: un solo archivo, sin dependencias. Ábrelo con doble clic o sírvelo con
`python3 -m http.server 8799 --bind 127.0.0.1` desde esta carpeta y entra a `http://127.0.0.1:8799/`.

## Cómo está organizada

Se pasa una diapositiva a la vez. Arriba se ve el **tema** (uno por persona) y «n de m» dentro del tema, por ejemplo «Transformaciones · 1 de 5». Cada diapositiva cabe en una pantalla: no se hace scroll. Si algo no cabe, se divide en otra diapositiva. Las flechas ← → (o los botones) recorren todas en orden; el menú de arriba salta a un tema. Temas, en el orden acordado en la reunión del 30 de noviembre:

| Tema | Qué cubre | Responsable |
|---|---|---|
| Portada | Qué quisimos hacer y la regla de bajo nivel | [por definir] |
| Los datos | Los cinco datasets, por qué cinco, cómo se trataron, división sin fuga y prueba externa | [por definir] |
| Modelos y métricas | Qué modelos usamos, por qué, métricas y cómo se optimizaron | [por definir] |
| Transformaciones | Foto y fórmula de pixelado, desenfoque, tapado y ruido; cómo se generan las alteradas | [por definir] |
| Arquitectura | Cómo decide el revisor (la vista general de las dos partes está en la última diapositiva de Transformaciones) | [por definir] |
| Límites | Por qué no detecta bien fotos grupales ni rostros girados; qué falta | [por definir] |
| Demo | La app en vivo (al final) | [por definir] |

No hay pestaña de resultados: las métricas y el demo la cubren.

## Cómo editarla

- Cada diapositiva es una `<section class="tab" id="tab-..." data-grupo="Tema" data-titulo="Nombre corto">`. Edita solo las de tu tema, para que los PR no choquen. Para añadir una, copia una y cámbiale `id`, `data-grupo` y `data-titulo`.
- Cada una trae un comentario `PARTE DE: [nombre]`: pon ahí quién la presenta.
- Las cifras salen de `borradores/experimentos.md`; escribe entre paréntesis el experimento que las respalda.
- Las notas para quien expone van en `<aside class="notas">` y se ven pulsando la tecla N. Las flechas ← → cambian de diapositiva.
- Lo marcado con fondo amarillo («Por completar») es trabajo pendiente: quita el recuadro cuando lo termines.

## Reglas

- El repositorio es público: **no subas fotos de personas, capturas de la cámara ni datos de los datasets**. Los recuadros `[imagen]` se llenan con imágenes de uso libre sin personas reales.
- Solo visión clásica: no menciones ni uses YOLO ni redes neuronales como parte del trabajo (el HOG de dlib, ya entrenado, se declara abiertamente).
- No inventes cifras: si no la mediste, déjala por completar.

## Demo

La pestaña Demo muestra la app que corre en tu computador (`http://127.0.0.1:8765`). Enciéndela antes con
`.venv/bin/python src/app_blur.py`. La app solo escucha en tu equipo; nadie más puede verla.
