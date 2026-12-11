# Ficha de modelos e hiperparámetros

Resumen de qué se entrenó, con qué datos y con qué valores, para la presentación y el documento técnico. Todo sale del código (`src/`) y de `experimentos.md`; entre paréntesis va el experimento. Dos modelos de visión por computador distintos: el **detector** (parte A) y el **revisor** (parte B). Las cifras de cada uno no se mezclan.

## Parte A · Detector de la cara principal

Cinco etapas: (1) siete fuentes proponen cajas; (2) se corrigen y se agrupan; (3) un clasificador de boosting decide cuáles son cara; (4) umbral 0,1 y máximo 3 caras; (5) la app esconde la cara.

| Fuente | ¿Entrenada por nosotros? | Valores |
|---|---|---|
| dlib HOG (frontal) | No (ya entrenado, con LFW) | `get_frontal_face_detector()`, umbral −1 para que sea permisivo |
| dlib girado +30° y −30° | No (el mismo modelo) | Se gira la foto al detectar; las cajas vuelven a la foto original (E41) |
| Haar frontal | No (OpenCV `frontalface_alt2`) | escala 1,1; vecinos 3; cara mínima 40 px |
| Haar de perfil | No (OpenCV `profileface`) | igual, y también sobre la foto espejada |
| HOG + SVM propio | Sí | Ventana 64×64, celdas de 8 px, bloques de 16 px (2×2 celdas), 9 orientaciones → 1.764 rasgos. `LinearSVC(C=0,01, max_iter=5000)`. Positivos: 7.580 (3.790 caras con 12,5 % de margen + espejo). Negativos: 54.318 (23.999 al azar + 30.319 difíciles, 2 rondas de minado). Detección: paso 8 px, pirámide ×1,05, umbral −0,5, 15 mejores (E13) |
| Cascada LBP propia | Sí | Ventana 24×24; rasgo MB-LBP de 3×3 bloques (8.464 posibles); Gentle AdaBoost con tablas de 256 votos; cada etapa sortea 3.000 rasgos; cada etapa debe dejar pasar ≥ 99,5 % de las caras y ≤ 50 % de los fondos. Resultado: 18 etapas, 516 rasgos, 8.000 caras (4.000 + espejo). Detección: pasar ≥ 16 de 18 etapas, caras desde 80 px, escala 1,1, paso 2, NMS IoU 0,3, tope 15 (E41, D21–D22) |

Foto en gris reducida a 640 px de ancho (la evaluación cuenta a 800 px).

**Agrupar:** cajas con IoU > 0,4 forman un grupo. **Corregir cajas:** tabla de desplazamiento y escala por fuente medida en train (E18).

**Clasificador de boosting:** `HistGradientBoostingClassifier(max_iter=500, learning_rate=0,05, early_stopping=True, validation_fraction=0,15, n_iter_no_change=20, random_state=semilla)`. Se entrena con 2.000 imágenes de train que los detectores propios no vieron (1.000 WIDER + 1.000 Open Images), ≈ 31.000 grupos marcados «cara» (IoU ≥ 0,5) o «no cara». Rasgos por grupo: mejor puntaje de cada fuente (−3 si la fuente no lo propuso), cuántas fuentes coinciden, puntaje del HOG+SVM sobre el recorte, altura relativa, posición, proporción, log del alto y rasgos extra (nitidez, contraste, brillo, gradiente, y el lugar del grupo frente a los demás de la imagen). Se probaron otros hiperparámetros (hojas, tasa, profundidad, regularización) y ninguno superó al valor por defecto más que el margen de error (E19). No se probó otro tipo de modelo.

**Umbrales:** 0,1 y máximo 3 caras, elegidos con val.

**Datos:** train 11.334 imágenes, val 2.353, test 2.407; división 70/15/15 por grupos de fotos casi iguales (dHash ≤ 6 bits), semilla 20261114. La única aumentación es el espejo horizontal.

**Puntos de la cara (no están en la app):** Ridge por punto sobre HOG + LBP, alfa elegido dejando uno fuera, con un paso de refinamiento local (E31–E32, D19). 4.935 caras de Facial Keypoints.

## Parte B · Revisor de alteraciones

Dos mecanismos que se combinan (E22): **reglas de píxeles** (sin entrenar) y **bosque aleatorio** (entrenado desde cero por nosotros).

**Datos (los generamos nosotros):** `src/generar_alteraciones.py` altera fotos de WIDER (solo WIDER, mismas divisiones) con el mismo código de la app (`src/ediciones.py`). Cada cara de 48 px o más se edita con probabilidad 0,6, con un tipo al azar entre desenfoque, pixelado, tapado y ruido, margen de 0 a 0,35, 40 % en óvalo y JPEG de calidad 70 a 98; el 15 % de las fotos queda sin editar. La etiqueta es la región exacta editada y su tipo. Train 3.000 fotos (semilla 1; el bosque usa 1.500), val 600 (semilla 2). No se generó test: el revisor no tiene prueba final.

**Etapa 1, «¿esta zona está alterada?»:** parches de 32×32 con paso 16. `RandomForestClassifier(n_estimators=150, max_depth=18, min_samples_leaf=3, class_weight="balanced", random_state=0)`. 20 rasgos por parche: log de la varianza del Laplaciano, gradiente medio, fracción de píxeles planos, desviación local, 9 «razones de cuadrícula» (bloques de 4 a 64 px alineados al (0,0)) y su mínimo, residuo frente a la mediana 3×3 (ruido), |dx − dy| y 4 de contexto (cada rasgo menos el promedio de los vecinos a 32 px). Parche alterado = ventana dentro de la región en ≥ 99 %; natural = sin nada alterado; ambiguos se ignoran; 120 naturales por imagen. Total: 218.743 alterados y 179.880 naturales. Umbral 0,95 (elegido con las primeras 150 imágenes de val); cierre morfológico 3×3, componentes conexos, margen de 16 px y área mínima de 40×40.

**Etapa 2, «¿de qué tipo?»:** otro bosque, `RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=0)`, sobre 22 rasgos de la región (nitidez dentro y fuera de la caja, píxeles planos, colores distintos, razones de cuadrícula, y residuo y contraste medidos en el 70 % central). Tipos de entrenamiento: 555 / 553 / 531 / 507.

**Reglas de píxeles (`src/analisis_pixeles.py`):** píxel plano si el rango en 3×3 ≤ 6 niveles; bloques candidatos con relleno ≥ 0,8 y lado ≥ 4; pixelado = bloques cuadrados alineados a la cuadrícula (tolerancia 2 px; ≥ 6 bloques si b < 24, ≥ 1 si b ≥ 24); tapado = zona plana de ≥ 40×40 con contraste ≥ 20 niveles frente a su borde.

**Combinar:** mandan las reglas; una caja del bosque entra solo si IoU < 0,3 con las de las reglas; luego se unen las cajas del mismo tipo que se tocan o están a ≤ 24 px.

**Qué se comparó (E9, E10, E21, E22):** bosque v1 frente a reglas, bosque v2 frente a reglas, y el combinado. Las reglas son más precisas, más rápidas (0,05 s frente a 0,5 s por imagen) y se pueden explicar; el bosque encuentra más desenfoques, ruido y óvalos. **No se compararon otros tipos de modelo** (SVM, k-NN, regresión logística, boosting) para el revisor: es una limitación que se debe decir.

**Resultados (validación, imágenes 150–300, una semilla):** recall 0,65, precisión 0,60, tipo correcto 0,96 entre las localizadas (E29). Solo zonas de 100 px o más (imágenes 150–600): 86 % encontradas, tipo 0,97 (E52). Sin prueba final.
