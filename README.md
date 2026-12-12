# deteccion-rostros

Proyecto final de Visión por Computador (Universidad Nacional). Solo visión clásica: **todo menos deep learning**.

Dos partes:

- **A · App que esconde caras.** Abre la cámara, un video o una foto, detecta la **cara principal** (1 a 3 caras; ver D13: las del fondo no son el objetivo) y las esconde con desenfoque, pixelado, tapado sólido o ruido, con un slider de intensidad por filtro. Corre en tu computador y solo escucha en `127.0.0.1`: el video nunca sale de tu máquina.
- **B · Revisor de imágenes alteradas.** Dada una imagen guardada, dice **dónde** se alteró una cara y **de qué tipo** (desenfoque, pixelado, tapado), analizando los píxeles.

Antes de tocar nada, lee `brief.md` (objetivo y reglas) y `borradores/decisiones.md` (qué se decidió y por qué). **Si trabajas con un asistente de IA (Claude Code, Codex, Cursor…), él lee `AGENTS.md`**: ahí están las reglas, los datasets que hay que descargar y el protocolo para entrenar y evaluar.

> ## Regla del curso: NO se puede usar YOLO (ni ninguna red neuronal)
> El profesor fijó que el proyecto es **solo visión clásica: todo menos deep learning**. Eso incluye **YOLO** (en cualquier versión), SSD, las redes de OpenCV (`cv2.dnn`, res10), YuNet, MediaPipe, MTCNN, dlib CNN y los embeddings tipo FaceNet, **aunque vengan preentrenados**. No instales `ultralytics`, `torch`, `tensorflow` ni `keras`.
>
> **Por qué:** esto es un curso de visión artificial. Saltar directo a YOLO se salta justo lo que se viene a aprender: cómo se detecta, se filtra y se analiza una imagen con las técnicas clásicas (convoluciones, gradientes, HOG, Haar, SVM, geometría). La idea es resolverlo con esas técnicas, entenderlas y poder defender cada paso.
>
> **Ojo con el nombre de un dataset:** `lylmsc/wider-face-for-yolo-training` (carpeta `entradas/wider-yolo`) dice «yolo» solo porque sus etiquetas están escritas en el *formato* que usa YOLO (un archivo de texto por imagen con `clase cx cy ancho alto`). **No usamos el modelo YOLO**: solo leemos esas cajas como texto.

## 1. Instalación

Probado en macOS con Python 3.13. En Linux y Windows no se ha probado.

```bash
git clone https://github.com/vincent-restrepo/deteccion-rostros.git
cd deteccion-rostros
python3 -m venv .venv
source .venv/bin/activate            # en Windows: .venv\Scripts\activate
pip install -r requirements-clasico.txt
```

`dlib` se compila al instalarse (tarda unos minutos y necesita un compilador de C++: en macOS, `xcode-select --install`; en Windows, Visual Studio Build Tools). `cmake` ya viene en los requisitos.

**Todos los comandos se corren desde la raíz del repositorio** (las rutas son relativas).

## 2. Correr la app (parte A)

```bash
python src/app_blur.py                              # cámara 0
python src/app_blur.py --fuente video.mp4           # un video
python src/app_blur.py --fuente foto.jpg            # una foto
python src/app_blur.py --puerto 8765                # puerto (por defecto 8765)
```

Por defecto la app usa el **detector combinado** de la cara principal (E15) si existen los modelos en `modelos/`; si faltan, avisa y usa Haar. Opciones: `--detector haar` (el anterior), `--umbral 0.2` (menos falsos positivos; por defecto 0,1, modo privacidad) y `--modelo modelos/fusion_equilibrado.pkl`.

**Reconocer transformación (parte B en la app):** tras «Guardar captura» aparece el botón «Siguiente: reconocer transformación →». Abre una segunda pantalla con la foto capturada; «Reconocer transformación» la analiza y dibuja un contorno rojo, con rótulo, donde detecta difusión (desenfoque), ruido, pixelado, tapado o colores reducidos. El reconocedor recibe **solo los píxeles de la foto** (no el modo, ni los parámetros, ni las cajas de la edición): `src/reconocer_transformacion.py`. Necesita `modelos/revisor_v2.pkl` (ver `borradores/guia-reproducir.md`); sin él, la app avisa. Sus límites están en E24. El botón «Comprobar metadatos» muestra lo que lleva el archivo (EXIF, comentarios, bytes extra, palabras de tipo o de caja) para demostrar que no hay pistas: `src/comprobar_metadatos.py`, E25.

Para probar la variante experimental del revisor (E46–E47), inicia con `python src/app_blur.py --revisor-experimental` y usa el mismo botón «Reconocer transformación».

**Calidad de cada cara (D23):** el panel «Calidad» muestra la nitidez (varianza del Laplaciano, con la cara llevada a 96 px de alto) y el brillo de cada cara que se está escondiendo. Se mide sobre el cuadro original, en el hilo de detección. **No se escribe ningún archivo** salvo que arranques con `--registro-calidad salidas_demo/calidad.csv`; el registro no guarda imágenes ni rutas, pero sí a qué hora hubo caras frente a la cámara. `--sin-calidad` lo apaga todo. Para medir fotos sueltas sin la app: `python src/calidad.py foto.jpg|carpeta [--caja X,Y,W,H] [--registro ARCHIVO]` (identifica cada imagen por su SHA-256, no por su nombre).

Abre <http://localhost:8765>. A la derecha eliges el filtro en un menú (desenfoque, pixelado, mosaico, tapado sólido, ruido) y mueves su slider. El **mosaico** (D23) revuelve los bloques de la cara con una semilla fija (42): es reproducible pero **se puede deshacer**, así que es una técnica de clase, no una protección. «Guardar captura» deja la imagen en `salidas_demo/` (esa carpeta **no** se sube a git). En macOS, la primera vez el sistema te pide permiso para usar la cámara.

## 3. Datos (no vienen en el repo)

Los datasets pesan GB y las fotos de personas no se publican. Todo lo derivado se regenera con los scripts de `src/`. Se usan estos (todos en Kaggle):

| Dataset | Enlace | Para qué |
|---|---|---|
| WIDER FACE YOLO (`lylmsc/wider-face-for-yolo-training`) | <https://www.kaggle.com/datasets/lylmsc/wider-face-for-yolo-training> | Entrenar y validar (es el `WIDER_train` oficial) |
| WIDER FACE (`mksaad/wider-face-a-face-detection-benchmark`) | <https://www.kaggle.com/datasets/mksaad/wider-face-a-face-detection-benchmark> | Solo la parte de validación, para la prueba final |
| Face detection dataset, de Open Images (`fareselmenshawii/face-detection-dataset`) | <https://www.kaggle.com/datasets/fareselmenshawii/face-detection-dataset> | Entrenar y validar |
| Dataset FDDB (`faizanarif15/dataset-fddb`) | <https://www.kaggle.com/datasets/faizanarif15/dataset-fddb> | Prueba externa, una sola vez |
| Facial Keypoints (`drgilermo/face-images-with-marked-landmark-points`) | <https://www.kaggle.com/datasets/drgilermo/face-images-with-marked-landmark-points> | Opcional: no lo usan la app ni la presentación |

Las cajas de las caras las dibujaron personas en esos datasets; nosotros solo las leemos y las pasamos a un mismo formato `(x, y, ancho, alto)`.

```bash
pip install -r requirements-datos.txt
# Credenciales de Kaggle: crea un token en https://www.kaggle.com/settings y guárdalo en ~/.kaggle/kaggle.json
python src/descargar_kaggle.py lylmsc/wider-face-for-yolo-training=entradas/wider-yolo   # WIDER (2,6 GB, CC0)
python src/descargar_kaggle.py fareselmenshawii/face-detection-dataset=entradas/faces-openimages   # Open Images, segundo dataset (4,6 GB)
python3 src/descargar_kaggle.py mksaad/wider-face-a-face-detection-benchmark=entradas/wider-mksaad   # WIDER (validación oficial, prueba final)
python3 src/descargar_kaggle.py faizanarif15/dataset-fddb=entradas/fddb   # FDDB (prueba externa)
python3 src/descargar_kaggle.py drgilermo/face-images-with-marked-landmark-points=entradas/keypoints-fkd   # opcional: Facial Keypoints (0,5 GB)
python src/dividir_wider.py                    # división sin fuga → datos/division_wider.csv (ya viene en el repo)
python src/generar_alteraciones.py train 3000 1 && python src/generar_alteraciones.py val 600 2 && python src/generar_alteraciones.py test 600 3
# versión 2 (4 tipos + óvalos): añade «v2» a cada comando; el revisor la usa con REVISOR_V2=1
```

**Guía completa para reproducir todo (datasets, hashes, divisiones, cifras esperadas): `borradores/guia-reproducir.md`.**

`datos/division_wider.csv` ya está versionado (la misma división para todos). Las 4.200 imágenes alteradas se generan en `datos/alteradas/` (≈ 600 MB, fuera de git).

## 3b. Detector de la cara principal (modelos que hay que entrenar)

Los modelos no vienen en el repo (`modelos/` está en `.gitignore`); quien los necesite listos los recibe aparte (por ejemplo, por Drive) y los copia en una carpeta `modelos/` en la raíz. Con los datasets ya descargados (sección 3) y las divisiones generadas, las versiones rápidas se entrenan en unos 15 minutos y el **modelo final, con la cascada LBP propia, tarda entre 3 y 4 horas** (las divisiones `datos/division_*.csv` ya vienen en el repo):

```bash
python src/hog_svm_cara.py entrenar 3000 1500 2 1                                   # HOG+SVM propio (2 min) → modelos/hogsvm_cara.npz
python src/ablacion_fusion.py cache 1000 0                                          # candidatas de 2.000 imágenes de entrenamiento con las 11 fuentes (≈ 10 min)
python src/ablacion_fusion.py correccion                                           # sesgo de caja de cada fuente (datos/correccion_cajas.json; ya viene en el repo)
python src/ablacion_fusion.py modelo dlib+haar+hogsvm+haar_perfil+extra+corr modelos/fusion_rapido.pkl           # versión rápida (la de la app)
python src/ablacion_fusion.py modelo dlib+dlib_espejo+haar+hogsvm+haar_perfil+extra+corr modelos/fusion_equilibrado.pkl
python src/ablacion_fusion.py modelo dlib+dlib_clahe+dlib_espejo+dlib_rot_mas+dlib_rot_menos+haar+hogsvm+haar_perfil+dlib_pad+dlib_rot_90+dlib_rot_270+extra+corr modelos/fusion_completo.pkl
```

**Modelo final de la app** (`modelos/fusion_lbp_giros30.pkl`, 7 fuentes: dlib, dlib girado ±30°, Haar frontal, Haar de perfil, HOG + SVM propio y cascada LBP propia):

```bash
python src/cascada_lbp.py entrenar --horas-max 3 --procesos 3                       # cascada LBP propia (≈ 1 h con 3 procesos) → modelos/cascada_lbp.pkl
python src/ablacion_fusion.py cache 1000 0                                          # candidatas con todas las fuentes (≈ 10 min)
python src/ablacion_fusion.py modelo dlib+haar+hogsvm+haar_perfil+extra+corr+lbp_propia+dlib_rot_mas30+dlib_rot_menos30 modelos/fusion_lbp_giros30.pkl
```

La app lo usa por defecto; si falta, usa `modelos/fusion_rapido.pkl` y avisa. En la corrida del 11 de diciembre de 2026 la cascada llegó a 20 etapas (la de la presentación, de otro integrante, llegó a 18). Medidas del modelo final en `borradores/experimentos.md` (E41, E51, E53) y matriz del detector en `bitacora.md`.

Medir: `python src/evaluar_principal.py val 5000 1 fusionrapido_t0.2` (también `fusioneq_t0.2` y `fusioncompleto_t0.2`; toda la validación; ver `borradores/experimentos.md`, E12–E18). **No uses `test`** hasta la evaluación final.

## 4. Experimentos y evaluación

Todos miden con la regla de alcance (caras de 48 px de alto o más) y el protocolo sin fuga de datos; la prueba se usa una sola vez al final.

| Qué | Comando |
|---|---|
| Cara principal: detectores y combinado (E12–E15) | `python src/evaluar_principal.py val 5000 1 haar_0grados,dlib_x1_t-0.4,fusionrapido_t0.2` |
| Detectores de caras (E7) | `python src/evaluar_caras.py 300 1 haar_0grados,giros_y_perfil,dlib_hog_x1,dlib_hog_x2,fusion` |
| Segunda etapa HOG+SVM (E11) | `python src/verificador.py extraer val 300 2 && python src/verificador.py extraer train 1500 1 && python src/verificador.py evaluar` |
| Verificar tu descarga (SHA-256) | `python src/hashes_datos.py verificar` |
| ¿`WIDER_val` repite imágenes de entrenamiento? | `python src/comprobar_wider_oficial.py` |
| Revisor por reglas de píxeles (E10) | `python src/analisis_pixeles.py evaluar val 300` y `python src/analisis_pixeles.py ver imagen.jpg` |
| Revisor entrenado, comparación (E9) | `python src/revisor.py entrenar 1500 && python src/revisor.py evaluar val 300` |

Los resultados y su interpretación están en `borradores/experimentos.md`. Los modelos entrenados (`modelos/*.pkl`) no se versionan: se regeneran con los comandos de arriba.

## 5. Estructura

```
src/app_blur.py              app web local (parte A)
src/ediciones.py             los filtros (y el mosaico, solo de la app); los usan la app y el generador de datos
src/calidad.py               nitidez y brillo de una cara, registro CSV y CLI (D23)
src/generar_mosaicos.py      imágenes con mosaico y medición del revisor, solo para E50
tests/                       pruebas BDD del punto 5 (python -m pytest tests/ -q; imágenes sintéticas)
src/detector_caras.py        detector clásico (Haar con giros y perfiles)
src/hog_svm_cara.py          HOG+SVM propio con minado de negativos (E13)
src/detector_fusion.py       detector combinado de la cara principal (E14, E15)
src/ablacion_fusion.py       caché de candidatas, ablación y entrenamiento del segundo paso
src/evaluar_principal.py     evaluación de la cara principal por dataset (D13)
src/analisis_pixeles.py      revisor por reglas de píxeles (parte B, método principal)
src/revisor.py               revisor entrenado (comparación)
src/verificador.py           candidatas permisivas + HOG+SVM propio
src/dividir_wider.py         división sin fuga de WIDER (dHash)
src/dividir_openimages.py    división sin fuga del segundo dataset (Open Images)
src/conjunto_principal.py    carga la «cara principal» de ambos datasets con cajas unificadas
src/generar_alteraciones.py  imágenes con caras alteradas y su verdad exacta
src/reconocer_transformacion.py  «Reconocer transformación»: contornos rojos por tipo sobre una foto (usa el revisor combinado)
src/comprobar_metadatos.py       «Comprobar metadatos»: qué lleva el archivo de la captura (sin pistas de dónde se alteró)
src/evaluar_caras.py         evaluación de detectores
src/cascada_lbp.py           cascada LBP propia (MB-LBP + AdaBoost), parte del detector final
src/prueba_final.py          prueba final del detector (E51), una sola vez
src/graficas_entrenamiento.py gráficas de entrenamiento y de validación (E53)
src/matriz_confusion_detector.py   matriz de confusión del detector (por grupos de cajas)
src/matriz_confusion_revisor.py    matriz de confusión del revisor
presentacion/                la presentación (index.html, una diapositiva por pantalla; ver presentacion/README.md)
brief.md, bitacora.md        objetivo, reglas y registro de cada paso
borradores/                  decisiones, experimentos, procesamiento de datos
entrega/                     material de la presentación (página interactiva del desenfoque)
```

## 6. Reglas del equipo

- **Privacidad:** no subas fotos ni videos de personas, ni capturas de la app (`salidas_demo/`, `datos/`, `entradas/` y `modelos/` están en `.gitignore`). Las fotos de prueba propias se usan solo en tu disco, con permiso de quienes salen.
- **`main` está protegido:** nadie sube directo. Crea una rama (`git checkout -b trabajo/lo-que-sea`), haz commit, `git push -u origin trabajo/lo-que-sea` y abre un Pull Request.
- **Documenta lo que haces:** una línea con fecha en `bitacora.md` por avance; las decisiones en `borradores/decisiones.md` y los experimentos (con su resultado, aunque salga mal) en `borradores/experimentos.md`.
- **Solo visión clásica:** sin redes neuronales (YOLO, SSD, DNN de OpenCV, MediaPipe, etc.). Haar, HOG+SVM (incluido el detector de dlib), LBP, k-NN, árboles y bosques, geometría y Fourier sí.
