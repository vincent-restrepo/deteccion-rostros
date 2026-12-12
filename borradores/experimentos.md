# Experimentos · deteccion-rostros

E1, E2, … con configuración y resultado. (Los resultados E1, E3, E5 y E6 del proyecto anterior, cuyo repositorio se eliminó, están resumidos en `antecedentes-proyecto-anterior.md`.)


## E7 · 2026-11-14 · Detectores clásicos con el alcance de D1 (caras ≥ 48 px de alto)
- Pregunta: con el alcance acordado, ¿cuánto recall y precisión dan Haar, Haar con giros y perfiles, dlib HOG (ampliación x1 y x2) y la fusión dlib+Haar?
- Datos: 300 imágenes al azar (semilla 1) de WIDER en formato YOLO (`entradas/wider-yolo`, solo para desarrollo, nunca la prueba final). Ancho máximo 800 px, IoU ≥ 0,5.
- Regla de conteo (D1): una cara menor de 48 px no suma al recall ni su acierto cuenta como falso positivo; solo la detección que no acierta ninguna cara cuenta como falso positivo.
- Código: `src/evaluar_caras.py` (cambiado hoy: ruta nueva, regla de D1, detector `fusion`). Salida cruda: `borradores/e7-bruto.log`.
- Resultado parcial: Haar 0°: recall 0,452, precisión 0,747 (48–96 px: 0,426; ≥96 px: 0,484), 0,05 s/imagen.
- Haar con giros y perfiles: recall 0,476, precisión 0,257 (849 falsos positivos), 0,79 s/imagen: los giros casi no suben el recall.
- dlib HOG x1: recall 0,478, precisión 0,955 (14 falsos positivos), 0,14 s/imagen. dlib HOG x2: recall 0,463, precisión 0,919, 0,52 s/imagen (ampliar x2 ya no ayuda con caras ≥48 px).
- Fusión dlib+Haar con giros: recall 0,496, precisión 0,262 (857 falsos positivos), 1,12 s/imagen. Sube el recall solo 0,018 sobre dlib x1 y arrastra los falsos positivos de Haar.
- Conclusión: dlib x1 es el mejor equilibrio (0,478 / 0,955, 0,14 s). Ningún método probado pasa de ≈0,50 de recall en WIDER con caras ≥48 px; para subirlo hace falta algo nuevo (p. ej. HOG+SVM propio con negativos difíciles, filtro de segunda etapa para podar falsos positivos de Haar). Se completa esta entrada al terminar.
- Límite: una sola muestra y una semilla; sirve para comparar métodos, no como cifra final.

## E8 · 2026-11-14 · Por qué la app no veía las caras del fondo (prueba de aula, cámara del portátil)
- Observación (Vincent, captura de una clase): se escondían las 3 caras más cercanas; varias personas del fondo (≈ 55–100 px de alto en el video de 1920 px) no se detectaban.
- Causa: la app reducía el video a 480 px de ancho antes de detectar (`ANCHO_DET = 480`); una cara de 55 px queda de ≈ 14 px, por debajo del mínimo de Haar (24 px).
- Prueba sobre la propia captura (1908×1088, solo para diagnóstico): a 480 px, 0 caras nuevas; a 960 y 1280 px, Haar con giros encuentra las 2 personas con lentes del fondo; dlib HOG x1 no las encuentra a ninguna escala (miran hacia abajo, no son frontales). Tiempos Haar con giros: 0,53 s (480), 1,31 s (960), 2,03 s (1280), 3,05 s (1908).
- Cambio hecho: `ANCHO_DET = 1280` y la detección pasa a un hilo aparte para que el video no se trabe (`hilo_deteccion` en `src/app_blur.py`).
- Resultado de la prueba en vivo: la detección tarda 0,4 s al inicio y ≈ 3,3 s después, y el video cae a ≈ 2,9 cuadros/s. Inaceptable (y el equipo se calentó mucho).
- Medición del costo real (sobre la captura del aula, 960 px): una detección frontal+perfil cuesta ≈ 0,6 s de procesador (aunque solo ≈ 0,1 s de reloj, porque OpenCV la reparte entre todos los núcleos). A 5 detecciones por segundo eran ≈ 3 núcleos llenos; esa fue la causa del recalentamiento. Los giros (13 ángulos × 2 cascadas) son lo más caro.
- Cambios hechos: (1) frontal a 960 px en cada vuelta, sin giros; (2) giros solo a 480 px y cada 2 vueltas; (3) perfil cada 3 vueltas; (4) tope de ≈ 2,5 detecciones por segundo (`INTERVALO = 0.4`); (5) video limitado a 20 cuadros/s; (6) el desenfoque se calcula sobre la región reducida a 1/4.
- Resultado (la captura del aula como fuente, sin cámara): 2 caras del fondo detectadas y escondidas, video a 16 cuadros/s, detección 54 ms de reloj, procesador ≈ 150–220 % (antes 270–420 %). Falta probar con la cámara real y con movimiento. No se midió recall: es una sola imagen de diagnóstico.
- Revisión de una captura real con la versión liviana (2026-11-14, `salidas_demo/captura-20261114-090250.jpg`, solo local; pixelado 64×64; aula con ≈ 8 personas): se esconden la cara cercana, la del borde izquierdo y la de la derecha. Fallos: (1) dos caras del fondo izquierdo sin esconder (≈ 55 px, con lentes rojos, y ≈ 40 px); (2) cajas demasiado grandes: la de la cara cercana cubre ≈ 800 px de ancho para una cara de < 400 px (margen 25 % + suavizado); (3) un recuadro grande a la derecha cubre pared y mesa (posible falso positivo o caja inflada; falta confirmarlo con «Mostrar cajas»). Pendiente de mejoras: recall en caras de 48–60 px, tamaño de caja, falsos positivos.

## E9 · 2026-11-14 · Revisor v1 (parte B): dónde y qué tipo de alteración
- Pregunta: con solo visión clásica, ¿se puede localizar una cara alterada y decir si es desenfoque, pixelado o tapado?
- Método (`src/revisor.py`): etapa 1, parches de 32×32 px (paso 16) → «alterado / natural» con un bosque aleatorio (150 árboles) sobre 18 rasgos: log de la varianza del Laplaciano, gradiente medio, fracción de píxeles planos, desviación local, 9 «razones de cuadrícula» (diferencia entre vecinos dentro de bloques frente a la de sus bordes, para bloques 4–64 alineados al (0,0)), su mínimo, y 4 rasgos de contexto (cada rasgo menos el promedio de los vecinos a 32 px). Los parches «alterados» son los que están completamente dentro de una región; los «naturales», los que no tocan ninguna. Los dudosos se ignoran al entrenar. Las zonas alteradas se unen en cajas (cierre morfológico + componentes conexos; la caja se amplía 16 px). Etapa 2: cada caja → tipo con otro bosque (300 árboles) sobre rasgos de la región entera (nitidez dentro y fuera, color plano, colores distintos, razones de cuadrícula).
- Datos: `datos/alteradas/` (ver `procesamiento-dataset.md`); entrenamiento con 1.500 de las 3.000 imágenes; se evalúa en validación (600). Prueba: sin tocar.
- Métrica: una región real cuenta como localizada si una caja predicha tiene IoU ≥ 0,5; después se mira si el tipo es correcto. Falsas = cajas que no aciertan ninguna región.
- Resultado (validación, 300 imágenes, 505 regiones; entrenado con 1.500 imágenes; `borradores/e9-bruto.log`): localiza 326 (recall 0,646) pero con 1.155 cajas falsas (precisión 0,220); tipo correcto en 80,7 % de las localizadas; 55 de 84 imágenes sin edición disparan alarma; 0,42 s por imagen. Por tipo (localizadas / reales): desenfoque 87/154 (tipo correcto 85), pixelado 139/200 (127), tapado 100/151 (51: 46 tapados se leen como desenfoque).
- Lectura: el bosque entrenado ve más desenfoques que las reglas, pero llena de falsas alarmas y confunde el tapado. Sirve como comparación (D6).

## E10 · 2026-11-14 · Revisor por análisis directo de píxeles, sin entrenar (método principal, D6)
- Método (`src/analisis_pixeles.py`): (1) píxeles «planos» = rango en 3×3 ≤ 6 niveles; (2) componentes planos rectangulares (relleno ≥ 0,8, lado ≥ 4) = bloques candidatos; (3) pixelado = bloques cuadrados de lado b ∈ {4…64} alineados a la cuadrícula del (0,0) y vecinos entre sí, con ≥ 2 colores distintos, ≥ 6 bloques válidos si b < 24 y ≥ 1 si b ≥ 24; se informa b; (4) tapado = rectángulo plano de ≥ 40×40 que no pertenece a una cuadrícula, con contraste ≥ 20 niveles frente a sus 6 px de alrededor y sin tocar el borde de la imagen; (5) desenfoque = zona rectangular (relleno ≥ 0,8, lado ≥ 40) donde la nitidez (log de la energía del Laplaciano en 15×15) cae ≥ 1,2 respecto de su entorno (gaussiana de σ = 24).
- Ajuste honesto: los umbrales de las reglas 3–5 se ajustaron en las primeras 150 imágenes de validación y se comprobaron en las otras 150 (pixelado+tapado: precisión 0,32 → 0,60 y recall 0,65 → 0,59 en las 150 de comprobación; desenfoque: 253 → 31 falsas alarmas con 23 → 20 aciertos). Prueba: sin tocar.
- Resultado final en validación (300 imágenes, 505 regiones, `borradores/e10-bruto.log`): localiza 294 (recall 0,582), 165 falsas (precisión 0,641); tipo correcto en 89,1 % de las localizadas; recall con tipo correcto 0,519; 18 de 84 imágenes sin edición disparan alarma; 0,05 s por imagen. Por tipo (localizadas / reales): pixelado 137/200 (tipo correcto 135; tamaño de bloque correcto en 81,5 %), tapado 103/151 (90 con tipo correcto), desenfoque 54/154 (37).
- Comparación con E9 (mismas 300 imágenes): las reglas tienen mejor precisión (0,64 vs 0,22), mejor tipo (0,89 vs 0,81), 7× menos falsas, 8× más rápidas y se pueden explicar; el modelo entrenado gana solo en recall de desenfoque (0,56 vs 0,35) y de lo demás empata. Recall total con tipo correcto: 0,519 vs 0,521.
- Puntos débiles: el desenfoque (una caída de nitidez no distingue un desenfoque artificial de un fondo desenfocado por la cámara) y los pixelados/tapados que no se localizan (≈ 30 %: región pegada al borde, bloques de colores casi iguales, cara de piel lisa). Vincent aceptó sostener lo del desenfoque en la exposición.
- Límites: las imágenes son sintéticas y generadas con el mismo código que la app; una sola corrida; los umbrales se ajustaron en validación (no en prueba). Pendiente: analizar los no localizados, probar con una captura real de la app, y la evaluación final única en prueba.

## E10b · 2026-11-14 · Revisor por píxeles: correcciones tras revisar capturas reales de la app
- Hallazgos en 4 capturas reales (`salidas_demo/`, solo local): (1) falsos «tapado» en lámparas del techo (franjas de ≈ 12×200 px) y pantallas negras; (2) bloques pixelados unidos con zonas lisas vecinas (cajas demasiado grandes); (3) la cara de la izquierda aparece con dos pixelaciones superpuestas (la app tenía dos cajas casi iguales sobre la misma cara), lo que rompe la cuadrícula; (4) muchos «desenfoque» de 48×48 sobre bloques lisos de la misma pixelación cuando esta no se reconoce.
- Cambios: filtro de proporción ancho/alto 0,35–1,8 (los datos de caras: 0,42–1,4, percentiles 1–99); el pixelado solo une componentes que encajan en la misma cuadrícula (origen alineado, lados ≤ b o múltiplos de b, para bloques vecinos de color casi igual que se funden).
- Resultado en validación (300 imágenes; antes → después): falsas 165 → 133; precisión 0,641 → 0,692; recall de localización 0,582 → 0,592; imágenes sin edición con alarma 18 → 13; tipo correcto 0,891 → 0,890. Una variante intermedia (sin permitir múltiplos de b) empeoró: pixelados localizados 137 → 95.
- Pendiente: en las capturas reales el pixelado de 64 px sigue partido en pedazos (algunos componentes empiezan a ≈ 10 px de la línea de la cuadrícula); tras unir cajas duplicadas en la app hay que volver a capturar y medir. Los umbrales siguen ajustados en validación; prueba sin tocar.

## E8b · 2026-11-14 · Regresión que introduje en la app y su arreglo
- Síntoma (capturas de Vincent): su cara, cerca de la cámara con gorra y lentes, no se escondía; sí la de otras personas.
- Causa: al bajar la detección a ≈ 2,5 por segundo (E8) dejé la votación en «5 de las últimas 9 detecciones», es decir ≈ 2 s quieto para confirmar una cara.
- Arreglo: se esconde desde la primera detección (D2: falso negativo peor) y se retiene 4 detecciones (≈ 1,6 s) tras perderla; entre detecciones las cajas siguen a la cara con flujo óptico (Lucas-Kanade sobre 16 puntos por caja); y las cajas que se solapan ≥ 50 % se unen (antes se pixelaba dos veces la misma cara). Probado con una foto y con pruebas unitarias del seguimiento; falta repetir con la cámara.
- Revisión de 3 capturas nuevas (2026-11-14 09:31–09:32, desenfoque en óvalo, solo local): se esconden la cara cercana de Vincent (óvalo de ≈ 530–590 px para una cara de ≈ 300 px: caja inflada) y 3–5 caras de fondo. Fallos: (1) en cada captura quedan 4–6 caras visibles de ≈ 50–70 px, varias con lentes (izquierda del aula y filas del fondo); (2) un óvalo de ≈ 250 px sobre una zona sin cara (falso positivo o caja con retraso); (3) cajas mal dimensionadas. El revisor por píxeles no encuentra nada en estas capturas (0 regiones): esperado, porque el óvalo con desenfoque suave no cumple «rectángulo con caída brusca de nitidez» (relleno 0,79 < 0,8); es el punto débil ya declarado.

## E11 · 2026-11-14 · Segunda etapa para el detector de caras: candidatas permisivas + HOG + SVM propio
- Motivo: en capturas reales quedaban 4–6 caras visibles de 50–70 px (varias con lentes), y en WIDER el recall se estancaba en ≈ 0,5 (E7). Hipótesis: dejar los detectores permisivos (más candidatas, también falsas) y que una segunda etapa entrenada decida, sube el recall sin hundir la precisión.
- Candidatas (`src/verificador.py`): Haar frontal alt2 y alt (escala 1,05, vecinos 1), Haar de perfil y de perfil espejado (vecinos 2) y dlib HOG con umbral −0,4 (x1). Se guardan fuente y puntaje de cada una.
- Segunda etapa: HOG de 64×64 del recorte (margen 15 %; 1.764 rasgos) + fuente, puntaje de dlib, log del alto, y acuerdo (cuántos detectores distintos proponen la misma caja) → SVM lineal (C = 0,05, clases balanceadas, rasgos normalizados). Positivo = candidata con IoU ≥ 0,5 con una cara en alcance (≥ 48 px de alto); negativo = IoU < 0,2 con cualquier cara (negativos difíciles: las falsas alarmas de los propios detectores); el resto se ignora al entrenar.
- Datos: entrenamiento = 1.500 imágenes del conjunto train de `datos/division_wider.csv` (semilla 1); evaluación = 300 de val (semilla 2). Prueba: sin tocar. Misma regla de conteo que E7 (D1).
- Resultado (validación, 300 imágenes, 746 caras en alcance; `borradores/e11-bruto.log`; entrenamiento con 16.517 candidatas de 1.500 imágenes: 7.381 caras y 9.136 falsas):
  - Candidatas permisivas por separado (recall / precisión): Haar alt2 0,524 / 0,296; Haar alt 0,519 / 0,421; perfil 0,221 / 0,477; perfil espejado 0,241 / 0,499; **dlib con umbral −0,4: 0,552 / 0,808**. Todas juntas, sin filtro: recall 0,630 (techo de la segunda etapa) y precisión 0,238.
  - Con segunda etapa (umbral del SVM → recall / precisión): −1,0 → 0,591 / 0,666; −0,5 → 0,578 / 0,727; 0,0 → 0,564 / 0,770; 0,5 → 0,555 / 0,801.
  - Referencia E7 (300 imágenes distintas, semilla 1): dlib x1 con su umbral por defecto 0,478 / 0,955.
- Lectura: (1) la mayor ganancia viene de bajar el umbral de dlib (recall 0,478 → 0,552, precisión 0,955 → 0,808), no de la segunda etapa; (2) el SVM propio sube el recall unos 0,04 más a cambio de precisión (F1 ≈ 0,64–0,66, igual que dlib permisivo solo: 0,656), así que como filtro no aporta mucho más que «dlib permisivo»; (3) el techo es el recall de las candidatas (0,63): lo que ningún detector propone, no lo rescata el filtro. Para subirlo hay que mejorar el origen (más resolución, giros, perfiles) y no el filtro.
- Límites: una sola muestra de 300 imágenes (comparaciones con E7 son de muestras distintas); WIDER es difícil (poses extremas, oclusión); no se midió el efecto en vivo. Prueba: sin tocar.
- Siguiente paso propuesto: usar dlib con umbral bajo (y el resto de candidatas como respaldo) en la app y comprobarlo con capturas reales.

## E12 · 2026-11-19 · Detectores clásicos sobre la «cara principal» (D13), por dataset
**Pregunta:** ¿qué tan bien encuentran hoy los detectores que ya tenemos la cara principal (la más grande, ≥ 96 px), en imágenes con 1 a 3 caras, y a qué costo?
**Método:** `src/evaluar_principal.py val 400 1 …`: 400 imágenes de validación de cada dataset (semilla 1) del conjunto de `conjunto_principal.py`; imágenes reducidas a 800 px de ancho; IoU ≥ 0,5; las caras etiquetadas de < 48 px no cuentan como falso positivo. Detectores sin entrenar con nuestros datos. Salida cruda: `borradores/e12-bruto.log`. **Prueba distinta a E7/E11 (regla de D1): no se comparan las cifras.**
**Resultado (recall de la cara principal / falsos positivos por imagen / precisión / segundos por imagen):**

| Detector | WIDER | Open Images |
|---|---|---|
| Haar frontal | 0,583 / 0,36 / 0,69 / 0,34 s | 0,532 / 0,33 / 0,70 / 0,26 s |
| Haar con giros y perfil | 0,603 / 1,66 / 0,34 / 3,5 s | 0,647 / 1,40 / 0,39 / 2,7 s |
| dlib HOG ×0 | 0,660 / 0,03 / 0,97 / 0,05 s | 0,605 / 0,04 / 0,95 / 0,04 s |
| dlib HOG ×1 | 0,652 / 0,05 / 0,95 / 0,20 s | 0,605 / 0,07 / 0,92 / 0,16 s |
| dlib HOG ×2 | 0,655 / 0,10 / 0,90 / 0,81 s | 0,608 / 0,15 / 0,85 / 0,67 s |
| dlib HOG ×1, umbral −0,4 | **0,725** / 0,28 / 0,78 / 0,20 s | **0,675** / 0,21 / 0,82 / 0,16 s |
| dlib HOG ×2, umbral −0,4 | 0,720 / 0,49 / 0,67 / 0,80 s | 0,682 / 0,48 / 0,67 / 0,67 s |

**Qué se ve:**
- Ningún detector clásico encuentra la cara principal más de ~73 % (WIDER) y ~68 % (Open Images) de las veces: **faltan 3 de cada 10 caras grandes**. Ahí está el margen de mejora.
- Bajar el umbral de dlib (−0,4) sube el recall ≈ 6–7 puntos a cambio de más falsos positivos (0,2–0,3 por imagen). Subir la escala (×2) casi no ayuda y cuesta 4 veces más tiempo.
- dlib ×0 con umbral por defecto es el más limpio y rápido (precisión 0,95–0,97; 0,05 s), pero pierde más caras.
- Haar con giros y perfil es inusable: 1,4–1,7 falsos positivos por imagen y 3–3,5 s por imagen.
- Open Images sale algo peor que WIDER con dlib (caras más variadas); que las cifras sean parecidas indica que el conjunto nuevo no es trivialmente más fácil.
**Límites:** 400 imágenes por dataset: el error estadístico del recall es de unos ±2,5 puntos (1 desviación), así que diferencias de 1–2 puntos no significan nada. Un solo corte de validación y una semilla. No se probó con webcam.
**Siguiente:** entrenar un HOG+SVM propio sobre este conjunto con negativos difíciles y compararlo con `dlib ×1, umbral −0,4` (el mejor hasta ahora).

## E13 · 2026-11-19 · HOG+SVM propio con minado de negativos difíciles (cara principal)
**Pregunta:** ¿un detector HOG+SVM entrenado por nosotros con WIDER + Open Images supera a dlib?
**Método:** `src/hog_svm_cara.py entrenar 3000 1500 2 1`: ventana 64×64 (HOG 9 orientaciones, celdas de 8 px), positivos = caras ≥ 48 px con 12,5 % de margen y su espejo (7.580), negativos = ventanas sin cara (23.999 al inicio), SVM lineal (C = 0,01), 2 rondas de minado de falsos positivos sobre 1.500 imágenes de entrenamiento distintas. Umbral escogido en una muestra de validación (semilla 2, 300 por dataset). Logs: `borradores/e13-entrenamiento.log`, `borradores/e13-umbral-bruto.log`.
**Resultado:** el minado se agotó: ronda 1 → 29.944 falsos positivos nuevos; ronda 2 → solo 375 (54.318 negativos al final). En validación, el umbral 0 da recall de la cara principal 0,523 (WIDER) / 0,487 (Open Images) con precisión 0,84 / 0,90; el umbral −0,25 llega a 0,683 / 0,653 pero con 1,3–1,7 falsos positivos por imagen. **No supera a dlib** (0,725 / 0,675 con 0,2–0,3 falsos positivos).
**Lectura:** un solo filtro de 64×64 entrenado con ~3.000 imágenes no alcanza a un detector entrenado con muchos más datos y varias vistas. Sirve como fuente de candidatas del detector combinado (E14), no como detector final. No se probó con más datos, otro tamaño de ventana ni otro C.

## E14 · 2026-11-19 · Detector combinado: varias fuentes + árboles con parada temprana + tope de 3 cajas
**Pregunta:** ¿se puede subir el recall de la cara principal sin disparar los falsos positivos combinando fuentes clásicas?
**Método:** `src/detector_fusion.py`. Candidatas de 7 fuentes (dlib HOG con umbral −1 sobre la imagen normal, con CLAHE, espejada y rotada ±15°; Haar frontal; HOG+SVM de E13), agrupadas por solapamiento (IoU > 0,4). Segundo paso: `HistGradientBoostingClassifier` (árboles con boosting) con **parada temprana** (128 de 500 árboles), 14 rasgos por grupo (puntaje por fuente, número de fuentes, puntaje del HOG+SVM sobre el grupo, tamaño y posición relativos, proporción). Entrenado con 2.000 imágenes de entrenamiento que E13 no vio (47.416 grupos; 2.448 caras). Tope de 3 cajas por imagen (D13). Umbrales (0,2 y 0,1) escogidos en una muestra de validación (semilla 2, 300 por dataset); medición final en **toda** la validación (804 WIDER + 1.549 Open Images). Logs: `borradores/e14-*.log`.
**Resultado (recall de la cara principal / recall de secundarias / falsos positivos por imagen / precisión / s por imagen):**

| Detector | WIDER (804) | Open Images (1.549) |
|---|---|---|
| dlib HOG ×0 | 0,629 / 0,446 / 0,04 / 0,95 / 0,06 | 0,602 / 0,466 / 0,05 / 0,94 / 0,05 |
| dlib HOG ×1, umbral −0,4 (mejor de E12) | 0,698 / 0,607 / 0,35 / 0,73 / 0,25 | 0,675 / 0,589 / 0,23 / 0,81 / 0,21 |
| **Combinado, umbral 0,2** | **0,756** / 0,646 / 0,18 / 0,85 / 1,9 | **0,750** / 0,624 / 0,17 / 0,86 / 1,6 |
| **Combinado, umbral 0,1 (modo privacidad)** | **0,775** / 0,670 / 0,33 / 0,76 / 2,0 | **0,759** / 0,645 / 0,29 / 0,79 / 1,7 |

**Lectura:** el combinado con umbral 0,2 gana 6–7 puntos de recall de la cara principal contra el mejor dlib **y** tiene menos falsos positivos; con umbral 0,1 gana más recall al mismo costo en falsos positivos. El error estadístico es de ≈ ±1,5 puntos (WIDER) y ±1,1 (Open Images), así que la ganancia es real. Aun así faltan ~1 de cada 4 caras principales.
**Límites:** los umbrales se escogieron en una muestra que forma parte de la validación (optimismo pequeño: se eligieron 2 valores); **no se ha tocado `test`**. Es lento: 1,6–2 s por imagen en 10 procesos (la app necesita ≈ 0,4 s). No se midió qué fuente aporta cuánto. No se probó con webcam.
**Siguiente:** quitar las fuentes que menos aportan para acelerar, mirar las caras que siguen fallando (lentes, perfiles, tamaño) y probar rasgos nuevos en el segundo paso.

## E15 · 2026-11-19 · Ablación del detector combinado y versiones rápida y equilibrada
**Pregunta:** ¿qué fuente de candidatas aporta de verdad, y se puede acelerar el detector de E14 (1–2 s por imagen) sin perder recall?
**Método:** `src/ablacion_fusion.py`. Se guardan una vez las candidatas de 2.000 imágenes de entrenamiento (las que E13 no vio) y de toda la validación (2.353) en `datos/cache_fusion.pkl` (fuera de git). Para cada subconjunto de fuentes se reagrupa, se reentrena el segundo paso (árboles con parada temprana, igual que E14) y se mide en validación: recall de la cara principal y falsos positivos por imagen, con tope de 3 cajas. Después, dos versiones se miden de punta a punta con `evaluar_principal.py`. Logs: `borradores/e15-*.log`.
**Tiempo por fuente (s por imagen de 800 px):** cada pasada de dlib ≈ 0,25–0,27 (hay cinco: normal, CLAHE, espejo, rotación +15°, −15°); Haar 0,08; HOG+SVM 0,05.
**Ablación (umbral 0,2; recall de la cara principal / falsos positivos por imagen; WIDER · Open Images):**

| Fuentes | WIDER | Open Images |
|---|---|---|
| Todas (E14) | 0,755 / 0,17 | 0,749 / 0,17 |
| Sin una fuente cualquiera (siete pruebas) | 0,746–0,762 / 0,15–0,18 | 0,733–0,748 / 0,16–0,19 |
| dlib + espejo + HOG+SVM | 0,752 / 0,21 | 0,745 / 0,19 |
| dlib + Haar + HOG+SVM | 0,749 / 0,16 | 0,726 / 0,18 |
| dlib normal + HOG+SVM | 0,740 / 0,19 | 0,716 / 0,19 |
| **Solo dlib normal** (con árboles y tope de 3) | 0,724 / 0,17 | 0,704 / 0,18 |

**Versiones (medición de punta a punta en toda la validación; tiempo en un solo proceso):**

| Versión | Fuentes | WIDER | Open Images | Tiempo |
|---|---|---|---|---|
| Rápida (`modelos/fusion_rapido.pkl`) | dlib + Haar + HOG+SVM | 0,746 / 0,18 | 0,726 / 0,18 | **0,30 s** |
| Equilibrada (`modelos/fusion_equilibrado.pkl`) | dlib + espejo + HOG+SVM | 0,754 / 0,20 | 0,745 / 0,18 | 0,42 s |
| Completa (`modelos/fusion.pkl`) | las siete | 0,756 / 0,18 | 0,750 / 0,17 | 1,02 s |
| dlib −0,4 (referencia) | — | 0,698 / 0,35 | 0,675 / 0,23 | 0,19 s |

**Lectura:** (1) Ninguna fuente es imprescindible: quitar cualquiera cuesta menos de 1,5 puntos (dentro del error estadístico). (2) **Gran parte de la mejora viene del segundo paso y del tope de 3 cajas, no de las fuentes extra**: solo dlib normal con árboles ya supera a dlib −0,4 solo, con la mitad de falsos positivos. (3) La versión rápida cabe en el presupuesto de la app (≈ 0,4 s por detección) y gana 4–5 puntos de recall frente a dlib −0,4 con la mitad de falsos positivos.
**Límites:** los modelos y umbrales se eligieron con la misma validación (optimismo pequeño); `test` sin tocar. Con 10 procesos en paralelo los tiempos salen ~3 veces mayores (competencia por CPU). Los falsos positivos de la ablación usan una regla de caras pequeñas aproximada, pero las versiones finales usan el evaluador oficial. No se probó con webcam.

## E16 · 2026-11-19 · Rasgos nuevos para el segundo paso y más datos de entrenamiento
**Pregunta:** ¿el segundo paso (árboles con parada temprana) mejora con 11 rasgos más (nitidez, contraste, brillo y bordes dentro de la caja; lugar de cada candidata por tamaño y por puntaje frente a las demás de la imagen) o con 3 veces más imágenes de entrenamiento (2.000 → 6.834)?
**Método:** `src/ablacion_fusion.py medir …+extra`, con `CACHE_ENTRENAMIENTO=datos/cache_fusion_grande.pkl` para el entrenamiento grande. Misma validación completa (804 + 1.549). Una primera corrida mezcló por error todas las variantes en una sola (el shell no separó los argumentos); se repitió bien. Logs: `borradores/e16-*.log`.
**Resultado (versión rápida, umbral 0,2; recall de la cara principal WIDER · Open Images):** sin rasgos nuevos 0,749 · 0,726 (2.000 imágenes) y 0,750 · 0,728 (6.834); con rasgos nuevos 0,756 · 0,743 (2.000) y 0,756 · 0,740 (6.834). Las 7 fuentes con rasgos nuevos: 0,767 · 0,765 (2.000) y 0,772 · 0,770 (6.834), contra 0,755 · 0,749 sin ellos (E15).
**Lectura:** los rasgos nuevos suben ≈ 0,7–1,7 puntos (en el borde del error estadístico, ±1,5); **3 veces más datos casi no cambia nada** (+0,1 a +0,2): los datos no son el cuello de botella. Se conservan los rasgos nuevos (no cuestan casi tiempo) y se entrena con 2.000 imágenes.
**Análisis de fallos:** con las 7 fuentes, a la cara principal la encuentra alguna candidata en 0,873 (WIDER) y 0,852 (Open Images) de los casos (el «techo»); el detector acierta 0,75: ≈ 12 puntos se pierden en el segundo paso. De las 332 caras principales sin ninguna candidata (de 2.353), un mosaico de 24 al azar (visto solo en local) mostró: perfiles o caras de espaldas, cabezas giradas casi 90°, caras cortadas por el borde, caras tapadas (casco, gorra, manos) y **2 etiquetas que cubren una multitud entera** (ruido del dataset, no se puede arreglar). Eso llevó a E17.

## E17 · 2026-11-19 · Cuatro fuentes nuevas de candidatas (perfil, borde reflejado, giros de 90°)
**Pregunta:** ¿se pueden encontrar las caras que ninguna fuente ve (perfiles, cortadas, giradas)?
**Método:** `src/detector_fusion.py` (`NUEVAS`): `haar_perfil` (cascada de perfil de OpenCV, imagen y su espejo), `dlib_pad` (borde reflejado 20 %: una cara cortada queda «completa» al otro lado del espejo), `dlib_rot_90` y `dlib_rot_270` (imagen girada 90° a cada lado; el mapeo de coordenadas se verificó girando 43 fotos: 43/43 en cada sentido). `ablacion_fusion.py agregar` suma solo las fuentes nuevas al caché. Se reentrena el segundo paso (con rasgos nuevos) para cada combinación y se mide en la validación completa; las versiones finales se miden de punta a punta con `evaluar_principal.py`. Logs: `borradores/e17-*.log`.
**Techo de candidatas:** 0,873 → **0,897** (WIDER) y 0,852 → **0,873** (Open Images) con las 11 fuentes. Caras que solo encuentran las nuevas: 25 el Haar de perfil, 18 y 14 las rotaciones de 90°, 4 el borde reflejado.
**Aporte de cada fuente nueva a la versión rápida (umbral 0,2; recall WIDER · Open Images):** base (con rasgos nuevos) 0,756 · 0,743; **+ Haar de perfil 0,770 · 0,768**; + borde reflejado 0,757 · 0,744; + rotaciones de 90° 0,761 · 0,744 (cuestan ≈ 0,5 s); las 11 fuentes 0,781 · 0,790.
**Versiones finales (validación completa; umbral 0,2 salvo indicación; recall de la cara principal / falsos positivos por imagen; tiempo en un solo proceso):**

| Versión | Fuentes | WIDER | Open Images | Tiempo |
|---|---|---|---|---|
| Rápida (app) | dlib + Haar + HOG+SVM + Haar de perfil | 0,765 / 0,22 | 0,765 / 0,20 | **0,36 s** |
| Rápida, umbral 0,1 | igual | 0,785 / 0,38 | 0,776 / 0,34 | 0,36 s |
| Equilibrada | + dlib espejado | 0,781 / 0,18 | 0,771 / 0,18 | 0,53 s |
| Completa | las 11 | 0,782 / 0,19 | 0,783 / 0,19 | 1,87 s |
| (E15, versión rápida anterior) | dlib + Haar + HOG+SVM | 0,746 / 0,18 | 0,726 / 0,18 | 0,30 s |
| (dlib −0,4, referencia) | — | 0,698 / 0,35 | 0,675 / 0,23 | 0,19 s |

**Lectura:** la mejor mejora por lo que cuesta es el Haar de perfil (+1,4 y +2,5 puntos por ≈ 0,06 s). Frente a dlib −0,4, la versión rápida gana **+6,7 y +9 puntos** de recall con menos falsos positivos. El borde reflejado y las rotaciones de 90° casi no sirven en el conjunto de la cara principal (se dejan en la versión completa). Queda ≈ 1 de cada 4 caras principales sin encontrar (parte son etiquetas ruidosas).
**Límites:** modelos y umbrales escogidos con la misma validación (optimismo pequeño); error estadístico ≈ ±1,5 puntos; `test` sin tocar; no se probó con cámara real; las cifras de segundos de `evaluar_principal.py` salen ~3 veces mayores por la competencia entre procesos (los de la tabla son de un solo proceso). Durante la medición aparecieron dos errores de código míos (un choque de nombres y la compatibilidad con modelos viejos) que se corrigieron antes de las cifras finales.

## E18 · 2026-11-19 · Corrección de cajas aprendida por fuente
**Pregunta:** ¿hay caras principales que sí se encuentran pero con la caja mal ajustada (IoU < 0,5), y se puede corregir?
**Hallazgo previo (solo mirando el caché de validación):** el 6,6 % de las caras principales tiene como mejor candidata una con IoU entre 0,3 y 0,5 (encontrada pero mal ajustada) y otro 3,9 % entre 0,1 y 0,3. Las cajas tienen un **sesgo sistemático**: las de dlib salen ≈ 1,09× más anchas y ≈ 0,82× más bajas que la etiqueta y ≈ 0,05 alturas más abajo; las de Haar de perfil, ≈ 1,4× más anchas. Es igual en WIDER y Open Images y en entrenamiento y validación (las etiquetas tienen proporción ancho/alto de 0,74–0,78; los detectores dan cajas casi cuadradas).
**Método:** `src/ablacion_fusion.py correccion` mide, **solo en entrenamiento**, para cada fuente el desplazamiento del centro y el cociente caja/etiqueta de ancho y alto (candidatas con IoU ≥ 0,4 con la cara principal) y lo guarda en `datos/correccion_cajas.json` (versionado: son 11 filas de números, sin imágenes). `detector_fusion.corregir()` rehace cada caja antes de agrupar. La tabla se guarda dentro de cada modelo. Se reentrena el segundo paso con las cajas corregidas. Logs: `borradores/e18-*.log`.
**Resultado en caché (validación completa, umbral 0,2; recall de la cara principal / falsos positivos por imagen, WIDER · Open Images):** versión rápida sin corrección 0,770 / 0,20 · 0,768 / 0,20; con corrección 0,775 / 0,17 · 0,781 / 0,18. Las 11 fuentes: 0,781 / 0,19 · 0,790 / 0,20 → 0,802 / 0,16 · 0,798 / 0,17.
**Versiones finales (detector real, validación completa; tiempo en un solo proceso):**

| Versión | WIDER | Open Images | Tiempo |
|---|---|---|---|
| Rápida, umbral 0,2 | 0,771 / 0,18 | 0,776 / 0,18 | 0,34 s |
| **Rápida, umbral 0,1 (la de la app)** | 0,784 / 0,30 | 0,788 / 0,28 | 0,34 s |
| Equilibrada, umbral 0,2 | 0,784 / 0,18 | 0,789 / 0,18 | 0,54 s |
| Completa (11 fuentes), umbral 0,2 | **0,806** / 0,16 | **0,795** / 0,17 | 1,88 s |
| (E17, rápida sin corrección, umbral 0,2) | 0,765 / 0,22 | 0,765 / 0,20 | 0,36 s |
| (dlib −0,4, referencia) | 0,698 / 0,35 | 0,675 / 0,23 | 0,19 s |

**Lectura:** la corrección sube el recall unos +0,5 a +2 puntos y **baja los falsos positivos** (menos cajas «casi bien» contadas como error), sin costo de tiempo. Frente a dlib −0,4, la versión rápida gana **+7 y +11 puntos** de recall con la mitad de falsos positivos o menos. Ya se encuentran ≈ 4 de cada 5 caras principales; el techo de candidatas (0,897 / 0,873) deja poco margen más sin fuentes nuevas.
**Límites:** la tabla viene del conjunto de entrenamiento de 2.000 imágenes; modelos y umbrales escogidos con la misma validación; error estadístico ≈ ±1,5 puntos; `test` sin tocar; sin cámara real. Para que los equipos no lo olviden: **si cambias las fuentes, repite `correccion` y reentrena** (la tabla y el modelo van juntos).

## E19 · 2026-11-19 · Hiperparámetros del segundo paso (resultado negativo)
**Pregunta:** ¿el segundo paso (`HistGradientBoostingClassifier`) mejora cambiando sus hiperparámetros?
**Método:** `HGB="…" src/ablacion_fusion.py medir dlib+haar+hogsvm+haar_perfil+extra+corr` sobre el caché (2.000 imágenes de entrenamiento; validación completa). Cinco configuraciones frente a la de referencia (hojas por defecto, tasa 0,05, parada temprana). Log: `borradores/e19-bruto.log`.
**Resultado (umbral 0,2, recall de la cara principal / falsos positivos, WIDER · Open Images):** referencia 0,775 / 0,17 · 0,781 / 0,18; 15 hojas 0,777 · 0,780; 63 hojas 0,767 · 0,779; regularización L2 y hojas mínimas 0,777 · 0,779; tasa 0,1 y profundidad 6: 0,777 · 0,781; tasa 0,03 y más iteraciones: 0,776 · 0,782. Con umbral 0,1 las diferencias son iguales de pequeñas (0,785–0,795).
**Lectura:** ninguna configuración supera a la de referencia por más que el error estadístico (≈ ±1,5 puntos). **El segundo paso ya no depende de sus hiperparámetros**; lo que queda por ganar está en las candidatas, los rasgos o las etiquetas ruidosas. Se conserva la configuración por defecto.
**Límites:** una sola semilla; seis configuraciones comparadas en la misma validación; no se probó otro tipo de modelo (bosque aleatorio, regresión logística) ni calibración de probabilidades.

## E20 · 2026-11-19 · Ancho de trabajo del detector (velocidad contra recall)
**Pregunta:** ¿hace falta trabajar a 800 px de ancho, o se puede bajar para ganar velocidad sin perder la cara principal?
**Método:** `ANCHO_EVAL=<ancho> src/evaluar_principal.py val 5000 1 fusionrapido_t0.1` (versión rápida con corrección de cajas, validación completa: 804 WIDER + 1.549 Open Images). Tiempo medido aparte, en un solo proceso, con 30 imágenes. Log: `borradores/e20-bruto.log`. Los modelos se entrenaron a 800 px y no se reentrenaron.
**Resultado (recall de la cara principal WIDER · Open Images / falsos positivos por imagen / recall de secundarias WIDER · Open Images / tiempo):**

| Ancho | Cara principal | FP | Secundarias | Tiempo |
|---|---|---|---|---|
| 480 px | 0,775 · 0,793 | 0,28 · 0,26 | 0,607 · 0,623 | 0,13 s |
| 560 px | 0,782 · 0,795 | 0,29 · 0,28 | 0,667 · 0,642 | 0,18 s |
| **640 px** | **0,792 · 0,790** | 0,29 · 0,27 | 0,676 · 0,652 | **0,24 s** |
| 800 px (E18) | 0,784 · 0,788 | 0,30 · 0,28 | ≈ 0,688 · 0,676 | 0,37 s |
| 1000 px | 0,784 · 0,790 | 0,30 · 0,30 | 0,693 · 0,679 | 0,54 s |

**Lectura:** el recall de la **cara principal** es igual entre 480 y 1000 px (todo dentro del error estadístico, ±1,5 puntos). Lo que se pierde al bajar son las caras **secundarias** (más pequeñas), y empieza por debajo de 640 px. **Decisión: la app trabaja a 640 px** (`ANCHO_FUSION`): misma cara principal, casi las mismas secundarias y un 37 % menos de tiempo (0,24 s contra 0,37 s).
**Límites:** una sola semilla; imágenes de WIDER y Open Images, no webcam (una cara de webcam ocupa más del cuadro que las de estos datasets, lo que favorece a anchos bajos, pero no está medido); los modelos no se reentrenaron a cada ancho.

## E21 · 2026-11-19 · Revisor v2: 5 tipos y óvalos (ruido y reducción de colores)
- Motivo: la app ya ofrece 5 alteraciones (desenfoque, pixelado, tapado, ruido, reducción de colores) y óvalos, pero el generador y el revisor solo conocían 3 tipos y rectángulos (hueco más grande de la app).
- Datos: `generar_alteraciones.py … v2` → `datos/alteradas_v2/` (train 3.000, val 600; test sin generar): 5 tipos al azar, 40 % de las ediciones en óvalo, ruido 30–100 %, 2–6 niveles de color. Mismas divisiones de WIDER (sin fuga).
- Método: `REVISOR_V2=1 src/revisor.py` (datos y modelo propios `modelos/revisor_v2.pkl`). Primer intento con los mismos rasgos de la v1: recall de localización 0,30 con 1.737 falsas (300 imágenes). Dos correcciones: (1) en los óvalos las etiquetas de parche usan la elipse real, no la caja; (2) rasgos nuevos: residuo frente a la mediana (ruido), distancia a una rejilla de 2–6 niveles por canal (posterización), y para el tipo, rasgos medidos en el centro de la región. Etapa 1 con 1.500 imágenes de entrenamiento.
- Umbral de la etapa 1 (ajustado en las primeras 150 de validación): 0,5 → 0,7 → 0,85 → 0,95 → 0,98 = precisión 0,30 / 0,45 / 0,54 / 0,60 con recall 0,57 / 0,59 / 0,52 / 0,41. Se eligió 0,95 y se comprobó en las otras 150.
- Resultado (validación, 300 imágenes, 518 regiones; umbral 0,95; suma de las dos mitades): localiza 267 (recall 0,52), 205 falsas (precisión 0,57), tipo correcto ≈ 0,95 entre las localizadas; en comprobación (150–300): 139/271, 95 falsas, alarma en 9 de 45 imágenes sin edición. Por tipo en comprobación (localizadas/reales): desenfoque 16/47, pixelado 33/48, tapado 34/67, ruido 46/60, colores 10/49.
- Comparación (mismas 300 imágenes v2): las reglas de píxeles, que solo conocen 3 tipos, localizan 105 (recall 0,20), 140 falsas (precisión 0,43), ruido y colores 0/219; pixelado 48/90 (mejor que el bosque), alarma en 13 de 92 sin edición. El bosque v2 duplica el recall total; las reglas siguen siendo mejores y más rápidas (0,05 s vs 0,5 s) en pixelado.
- Lectura: el bosque entrenado ya cubre los 5 tipos y los óvalos; el cuello de botella es la localización (cajas), no el tipo. Colores y desenfoque son lo más flojo (≈ 0,2–0,35).
- Límites: datos sintéticos; umbral ajustado en validación; una corrida; `test` sin tocar. Pendiente: combinar reglas (pixelado) + bosque (resto), mejorar la agrupación de cajas, reentrenar con las 3.000 imágenes.

## E22 · 2026-11-19 · Revisor combinado: reglas (pixelado, tapado) + bosque v2 (resto)
- Método (`src/revisor_combinado.py`): las cajas de pixelado y tapado de las reglas de píxeles mandan; las del bosque v2 (umbral 0,95) se añaden si no se solapan (IoU < 0,3) con ellas.
- Resultado (validación, imágenes 150–300, 271 regiones; antes = bosque solo): localiza 153 (recall 0,513 → 0,565), 128 falsas (95 → 128; precisión 0,594 → 0,544), tipo correcto 0,954, alarma en 12 de 45 sin edición (9 → 12). Por tipo: pixelado 33 → 38 de 48, tapado 34 → 42 de 67, desenfoque 17/47, ruido 46/60, colores 10/49.
- Lectura: gana cobertura en pixelado y tapado a cambio de ≈ 5 puntos de precisión; no cambia el cuello de botella (desenfoque y colores). Una sola corrida, mitad de validación; `test` sin tocar. Queda como opción, no como mejora clara.

## E23 · 2026-11-19 · Landmarks M1: datos y piso (la forma media)
- Datos: Facial Keypoints (espejo `drgilermo/face-images-with-marked-landmark-points`; 7.049 caras de 96×96 en gris, 15 puntos). Solo 2.140 caras tienen los 15 puntos; los 4 «básicos» (centro de cada ojo, punta de la nariz, centro del labio inferior) están en ≈ 7.000 (ojos 7.039/7.036, nariz 7.049, labio inferior 7.016); los otros 11 puntos, en ≈ 2.270 (decisión: M2 usa solo los 4 básicos y se entrena con las filas que los tengan; M3 usa las 2.140 completas o un modelo por punto con sus filas disponibles).
- División (`src/keypoints_datos.py dividir`): por grupos de repetidas con dHash ≤ **1** bit (a 6 bits, como en WIDER, el encadenamiento dio un grupo de 1.980 de 7.049 y dejó la validación vacía; a 3 bits ya hay grupos de 146). 6.409 grupos (602 con repetidas; ≈ 16 % de las imágenes tienen un gemelo exacto), reparto 70/15/15: train 4.935, val 1.057, test 1.057. Diferencia con M1 de la estrategia (85/15): el conjunto de prueba de la competencia no trae etiquetas, así que reservo un `test` propio y no lo toco.
- Piso (predecir siempre la forma media de train; validación, 1.048 caras con los 4 puntos): **NME 0,148** (error medio = 15 % de la distancia entre ojos, que es ≈ 36 px); por punto: ojo izquierdo 0,116, ojo derecho 0,109, nariz 0,179, labio inferior 0,186; RMSE 3,91 px sobre todos los puntos disponibles.
- Lectura: este es el número a superar en M2; un modelo con NME > 0,148 no cuenta como logro. Los puntos de la línea media (nariz, boca) son los que más cuestan al piso: ahí se espera la mejor ganancia.
- Límites: dataset de caras frontales recortadas y alineadas (no representa caras de la cámara con pose libre); licencia desconocida (uso académico); sin modelo todavía.

## E24 · 2026-11-25 · «Reconocer transformación» dentro de la app (revisor conectado)
- Qué se hizo: en `app_blur.py`, tras «Guardar captura» aparece una flecha («Siguiente: reconocer transformación →») que lleva a una segunda pantalla con la foto y el botón «Reconocer transformación». Rutas nuevas: `/captura.jpg`, `/reconocida.jpg`, `POST /reconocer`. El reconocedor (`src/reconocer_transformacion.py`) usa el revisor combinado (E22: reglas para pixelado y tapado + bosque v2 a umbral 0,95) y dibuja un contorno rojo con rótulo por tipo.
- **Independencia (requisito de Vincent: nadie puede decir que se pasa información de dónde están las modificaciones):** `reconocer(img)` recibe solo los píxeles; no lee el modo, los parámetros, las cajas de la edición ni el detector de caras. Comprobado: en un proceso aparte, leyendo solo el JPG guardado, da el mismo número de zonas que dentro de la app en los 5 modos.
- Mejora medida (paso de unir cajas vecinas del mismo grupo, hueco 24 px; tapado y colores en un mismo grupo; validación sintética v2, imágenes 150–300): precisión 0,544 → 0,631 con recall 0,565 → 0,568 (falsas 128 → 90, tipo correcto 0,954 → 0,968). Un hueco mayor para tapado/colores (60 y 100 px) bajó el recall (0,542 y 0,535) y no se usó.
- Prueba real por las rutas de la app (foto de WIDER 1024×640 con 2 caras grandes como fuente; no cámara): desenfoque 2/2 caras, ruido 2/2, colores 2/2, pixelado 2/2; tapado en óvalo: una cara en una caja (2.ª cara partida en 3 trozos). Tiempo del análisis ≈ 0,6–0,7 s. Rótulos sin tildes (OpenCV no las dibuja); la lista de la página sí las lleva.
- Límites: una sola foto de prueba, de WIDER, con el filtro de la app puesto sobre esa foto; no es cámara real (cámara, luz y compresión de video pueden cambiar el resultado); el revisor tiene recall ≈ 0,5 y desenfoque suave débil en datos sintéticos (E21–E22); pueden aparecer zonas de más (el tapado deja trozos sueltos). Pendiente: probar con capturas reales de la cámara y anotar aciertos y fallos.

## E25 · 2026-11-28 · Botón «Comprobar metadatos» (demostrar que el archivo no guía al reconocedor)
- Pregunta: ¿el archivo de la captura, que es lo único que lee el reconocedor, trae alguna pista de dónde o cómo se alteró la cara?
- Qué se hizo: `src/comprobar_metadatos.py` lee los bytes del JPG guardado (sin usar nada de la app) y reporta: tamaño, dimensiones, SHA-256, lista de partes del archivo (cabecera JFIF, tablas de calidad y compresión, datos), si trae EXIF/XMP o comentario, cuántos bytes hay después del final de la imagen y si aparecen palabras como desenfoque, pixelado, tapado, ruido, colores, óvalo, caja, región. En la app: botón «Comprobar metadatos» en la segunda pantalla, ruta `POST /metadatos`.
- Resultado (captura hecha por la app con cv2.imwrite): limpio; solo las partes estándar (JFIF, 2 tablas de calidad, tamaño, 4 tablas de compresión, datos); sin EXIF, sin comentario, 0 bytes sobrantes, ninguna palabra.
- Prueba de que el detector detecta: el mismo archivo con un comentario «zona pixelado…» (marcado: comentario y palabra), con un bloque EXIF (marcado) y con «caja=…» pegado al final (marcado: bytes sobrantes y palabra). Los tres se marcan; el original no.
- Límites: demuestra que el **archivo** está limpio; que el reconocedor no lee nada más se sostiene por el código (`reconocer(img)` recibe solo los píxeles) y por la prueba de E24 (un proceso aparte con solo el JPG da el mismo número de zonas). Los píxeles mismos sí llevan la huella de la edición: eso es lo que el revisor detecta y es legítimo. Una sola captura de prueba, con una foto como fuente, no con la cámara.

## E26 · 2026-11-28 · Demasiadas zonas en una captura real: ancho de trabajo del reconocedor
- Qué pasó (capturas de la cámara de Vincent, 1920×1080, con dos caras tapadas con ruido): «Reconocer transformación» marcó 21 zonas (18 de difusión sobre la pared, el techo y los portátiles, 2 de tapado y 1 de ruido que unía las dos caras); en una segunda captura, 15 (12 de difusión).
- Causa probable: el revisor se entrenó y se midió con fotos de **1024 px de ancho** (todas las de `datos/alteradas*`); una foto de 1920 px hace que los parches de 32×32 cubran menos escena y las zonas lisas de la pared parezcan desenfoque. No se comprobó nada más (compresión de video, luz).
- Prueba (las dos capturas; no es una muestra, solo un caso): reducir la foto antes de analizar y devolver las cajas en las coordenadas originales. Zonas por ancho de trabajo (captura 1 / captura 2): 1920 → 21 / 15; 1280 → 5 / 3; 1024, 800 y 640 → 0 / 0 (**también se pierde el ruido**: al reducir tanto, el promedio borra el grano). Se eligió **1280**.
- Resultado con 1280 (`ANCHO_TRABAJO` en `src/reconocer_transformacion.py`): captura 1: las dos caras de ruido, cada una con su caja, más 3 zonas falsas pequeñas sobre un portátil (2 tapado, 1 difusión; confianza 0,36–0,64); captura 2: la cara de ruido más 2 falsas pequeñas. Las fotos de 1024 o menos no cambian (la validación sintética no se toca).
- Límites: el ancho se eligió mirando estas dos capturas, así que **no es una cifra de generalización**; quedan falsas alarmas pequeñas sobre superficies lisas; no se probó con otros tamaños de cámara ni con otras escenas. Siguiente paso, si se quiere: generar alteraciones sobre capturas de cámara de varias escenas y medir recall y falsas por imagen con y sin este ancho.

## E27 · 2026-11-28 · El ancho de trabajo (E26) rompía el pixelado: las reglas de bloques van a resolución original
- Qué pasó: con una captura de cámara con dos caras pixeladas (1920×1080), tras E26 el reconocedor marcó trocitos sueltos de «Pixelado» (49×64, 82×48 px…) en vez de las dos caras.
- Causa: las reglas de píxeles buscan la cuadrícula de bloques; al reducir de 1920 a 1280 (×0,667) los bloques dejan de ser de tamaño entero y la regla los parte. Comprobado: las reglas solas, a 1920, dan 2 zonas pixeladas, una por cara ([686,560,1120,1080] y [1264,624,1441,856]); a 1280 dan 3 trozos.
- Cambio: en `reconocer()`, las reglas (pixelado y tapado) se aplican a la foto original y el bosque (difusión, ruido, colores) a la reducida; las cajas del bosque vuelven a las coordenadas originales y el combinado sigue igual (el bosque aporta si IoU < 0,3 con las reglas). Fotos de 1024 px o menos: sin cambio.
- Resultado en la captura de las caras pixeladas: dos zonas «Pixelado», una por cara; más 2 falsas pequeñas de «Tapado» sobre un portátil (confianza 0,36 y 0,67). Las capturas con ruido de E26 no cambian (2 caras de ruido + 3 falsas pequeñas; 3 zonas en la segunda).
- Límites: una captura por caso, elegidas después de ver los fallos; no es medición. Falta medir sobre capturas de cámara de varias escenas, con cada tipo de alteración.

## E28 · 2026-11-28 · Revisión de «Reconocer transformación» con las capturas reales de la cámara (todas las formas)
- Qué se hizo: se corrió `reconocer()` (con E26 y E27) sobre las 13 capturas de 1920×1080 de la cámara de Vincent en `salidas_demo/` (no se alteró ninguna) y se miraron una por una. No hay verdad de terreno anotada: es una revisión visual, no una medición. Además, en validación sintética (200 imágenes de `val` v2, sin el paso de unir), se midió el efecto de descartar zonas pequeñas.
- Por tipo y forma, en cámara:
  - Pixelado en rectángulo (090250, 101327, 101910): bien, una caja por cara. En 092334 aparecen trozos sueltos de «Tapado» y «Pixelado» alrededor de un pixelado de fondo.
  - Difusión en óvalo (093151, 093158, 093200, 103038, 210225): localiza la cara en las 5, pero la caja es el rectángulo que rodea al óvalo y arrastra fondo; en 103038 junta dos óvalos en una sola caja.
  - Ruido en óvalo (100856, 100859): bien (cada cara con su caja).
  - Tapado en óvalo negro (101209): se reconoce el tipo pero la cara sale partida en 3–4 cajas que no cubren el óvalo (límite ya conocido, E22).
  - **Reducción de colores: ninguna captura de cámara; no se pudo revisar.** Tampoco hay capturas de cámara de desenfoque, ruido o tapado en rectángulo: la matriz tipo × forma no está completa.
- Falsas alarmas: en casi todas las capturas, 2–5 cajas pequeñas de «Difusión» o «Tapado» sobre luces del techo, la pared y los portátiles.
- Medición en validación sintética (200 imágenes, 314 zonas reales, sin unir): 360 zonas marcadas, 181 aciertos, 179 falsas (precisión 0,50, recall 0,58). Por tipo, falsas/marcadas: tapado 73/115, colores 37/51, pixelado 31/75, desenfoque 34/46, ruido 4/73 (**ruido es el tipo fiable; tapado y colores son los que más falsean**).
- Filtro de tamaño mínimo (lado menor ≥ fracción del ancho): ≥0,04: precisión 0,54, recall 0,56; ≥0,05: 0,63 y 0,48; ≥0,06: 0,62 y 0,44; ≥0,08: 0,70 y 0,25. Se pierde casi tanto recall como se gana precisión (la mitad de las zonas reales miden menos de 0,072 del ancho, y 17 de los aciertos de ruido son pequeños). **No se aplicó.**
- Siguientes pasos que parecen valer la pena (no hechos): (1) para el tapado, componentes conectados de color plano + elipse ajustada, en lugar de bloques sueltos; (2) ajustar la caja al óvalo; (3) capturar con la cámara cada tipo × forma (10 fotos) y anotar la verdad de terreno para medir de verdad.
- Límites: revisión a ojo, sobre capturas que ya se habían visto fallar (sesgo); cifras sintéticas en imágenes de 1024 px, no de cámara.

## E29 · 2026-11-28 · Se quita la reducción de colores del alcance (decisión de Vincent)
- Decisión: Vincent no tiene interés en la reducción de colores. Motivos que la respaldan: es el tipo con peor precisión en validación sintética (37 de 51 zonas marcadas eran falsas, E28) y no hay ninguna captura de cámara para revisarlo.
- Qué cambia: la app ya no ofrece «Reducción de colores» ni su control de intensidad, y el servidor ignora `modo: colores`; el reconocedor descarta cualquier zona que el bosque etiquete como «colores» y ya no une tapado con colores. Sobre las 13 capturas de cámara el número de zonas no cambia (ninguna se etiquetaba así).
- **Ampliación el mismo día (Vincent: «no debería aparecer en la app ni en ninguna parte»):** se quitó también de `ediciones.py`, del generador v2 (ahora 4 tipos), de `revisor.py` (tipos y rasgos de posterización) y de los documentos (D18). Se regeneraron las alteradas v2 (`generar_alteraciones.py train 3000 1 v2` y `val 600 2 v2`, **otro conjunto de imágenes**, porque cambia la secuencia aleatoria) y se reentrenó el revisor v2 (`REVISOR_V2=1 revisor.py entrenar 1500`: 218.743 parches alterados, 179.880 naturales; regiones para el tipo: pixelado 555, tapado 553, desenfoque 531, ruido 507). El modelo y los datos de 5 tipos quedaron respaldados en local (`respaldo-5tipos/`, no se sube).
- Resultado (validación v2 nueva, imágenes 150–300, umbral 0,95, combinado reglas + bosque, **sin** unir zonas): localizadas 158 de 242 (recall 0,653), 106 falsas (precisión 0,598), tipo correcto 0,962; con tipo y lugar 0,628. Por tipo: desenfoque 24/62, pixelado 46/53, tapado 36/60, ruido 52/67. Imágenes sin edición con alarma: 7/45. Bosque solo: recall por tipo ruido 0,701, pixelado 0,69, 1.014 falsas en 300 imágenes.
- **No son comparables con E21–E24** (5 tipos, otro conjunto de imágenes): sin el tipo más difícil, el recall y la precisión generales suben. Las cifras de E21–E24 quedan como historia.
- Capturas de cámara (las 13 de E28) con el modelo nuevo: ruido y pixelado siguen bien (100859 con 2 zonas de ruido; 101910 y 101327 con 2 de pixelado); el tapado en óvalo (101209) pasa de 4 trozos a 1 zona; siguen las falsas pequeñas de difusión y tapado.
- Límites: una sola semilla; la validación nueva se generó después de decidir quitar el tipo; sin conjunto `test` v2 (sigue sin generar); recall ≈ 0,65, no 1.

## E30 · 2026-11-28 · Pixelado con bloques de tamaño libre (las reglas solo conocían 9 tamaños)
- Qué pasó: en 3 capturas de cámara con las caras pixeladas con bloques grandes (110815, 110835, 110836), el reconocedor marcó 11–12 zonas, casi todas «Tapado», y solo 1 «Pixelado».
- Causa: `analisis_pixeles.py` acepta una cuadrícula solo si el bloque mide 4, 6, 8, 12, 16, 24, 32, 48 o 64 px (± 2). La app deja elegir cualquier valor de 4 a 64; en esas capturas el período de la cuadrícula es ≈ 37 px (medido por autocorrelación de los bordes), que no encaja en la lista, así que cada bloque plano se leía como un tapado suelto.
- Cambio: se aceptan también los tamaños de 20 a 64 px que no están en la lista (`LIBRES`), con la condición de que haya al menos 3 bloques alineados del mismo tamaño (`MIN_VALIDOS_LIBRE = 3`), para no confundir un cuadrado plano suelto con una cuadrícula.
- Resultado: capturas 110815 / 110835 / 110836: 11 / 12 / 12 zonas → 2 / 3 / 4, y las dos caras de cada una salen con **una sola caja «Pixelado»** que las cubre. Quedan 1–2 trocitos de «Tapado» pegados al borde de una caja. Las otras 13 capturas de cámara no cambian; la validación sintética tampoco (300 imágenes: 154 reales de desenfoque, 200 de pixelado…, mismas cifras antes y después, 13 alarmas en 84 imágenes sin edición en ambos casos).
- Límites: la validación sintética solo usa los tamaños de la lista, así que **no mide la mejora**; la prueba real son 3 capturas elegidas después de ver el fallo. Los bloques libres menores de 20 px no se cambiaron. Siguen las falsas pequeñas de «Tapado», y en 110749 (tapado en óvalo) el reconocedor deja trozos y una zona de «Pixelado» y otra de «Difusión» que no existen.

## E38 · 2026-11-30 · Margen de la caja de la app: cuánto de la cara tapa y cuánto de más
- Pregunta: `MARGEN = 0,25` es fijo y nunca se justificó con datos. ¿Qué margen cubre la cara con el mínimo de área tapada de más, para el óvalo (desenfoque, tapado, ruido) y para el rectángulo (pixelado)?
- Método: se corre el detector de la app (`modelos/fusion_rapido.pkl`, umbral 0,1, ancho de trabajo 640 px, gris con `INTER_AREA`, igual que `hilo_deteccion`) sobre `val` de la cara principal (`conjunto_principal.cargar("val")`). Solo cuentan las imágenes donde la cara principal se detectó (IoU ≥ 0,5 con la etiqueta): la cobertura se mide **dado que** se detectó; el recall ya está en E20. Para cada margen (0; 0,05; …; 0,40) se construye la misma región que la app (`ediciones.region`, con bloque 16 alineado en el pixelado) y, para el óvalo, la misma elipse inscrita que `ediciones.editar`. Se rasteriza y se mide contra la caja etiquetada de la cara.
- Métricas (por dataset): cobertura = área de la caja etiquetada que queda escondida / área de la caja etiquetada (media y fracción de imágenes con cobertura ≥ 0,95 y ≥ 0,90); exceso = área escondida / área de la caja etiquetada (media y mediana).
- Criterio fijado antes de medir (propuesto; **pendiente de confirmación del equipo**, porque la prioridad del proyecto es que un falso negativo pesa más que tapar de más): el mejor margen es el menor cuya cobertura media sea ≥ 0,95 en **los dos** datasets para el óvalo. Si ninguno lo alcanza, se reporta y se decide por escrito (no se cambia el criterio después de ver la tabla).
- Datos y semilla: toda la validación (804 WIDER + 1.549 Open Images); no hay muestreo, así que no hay semilla. `test` no se usa. Mismas imágenes para todos los márgenes.
- Límite conocido de antemano: la etiqueta de WIDER y la de Open Images no tienen el mismo estilo de caja (el detector ya lleva una corrección de caja por fuente, E18), y la cobertura se mide contra la caja etiquetada, no contra la piel visible. Es una medición sobre fotos fijas: no dice nada del movimiento (suavizado temporal).
- Resultado (toda la validación: 804 WIDER + 1.549 Open Images; la cara principal se detectó en 634 y 1.233 de ellas, 1.867 de 2.353; salida cruda en `borradores/e38-bruto.log`). Cobertura media de la caja etiquetada / fracción de imágenes con cobertura ≥ 0,95 / exceso medio (área escondida ÷ área de la cara):

  | Forma · margen | WIDER | Open Images |
  |---|---|---|
  | óvalo 0,15 | 0,952 / 0,674 / 1,37 | 0,930 / 0,521 / 1,28 |
  | **óvalo 0,20** | **0,976** / 0,847 / 1,58 | **0,961** / 0,739 / 1,47 |
  | óvalo 0,25 (el actual) | 0,989 / 0,934 / 1,81 | 0,979 / 0,865 / 1,69 |
  | óvalo 0,30 | 0,994 / 0,967 / 2,05 | 0,988 / 0,913 / 1,90 |
  | rectángulo 0,10 | 0,983 / 0,874 / 1,59 | 0,971 / 0,779 / 1,49 |
  | rectángulo 0,25 (el actual) | 0,999 / 0,992 / 2,43 | 0,997 / 0,976 / 2,26 |

- Lectura con el criterio fijado de antemano (óvalo, cobertura media ≥ 0,95 en los dos datasets): **el menor margen que lo cumple es 0,20** (0,15 falla en Open Images: 0,930). Pasar de 0,25 a 0,20 baja el área escondida en ≈ 13 % (exceso 1,81 → 1,58 y 1,69 → 1,47), pero también baja la fracción de imágenes con cobertura ≥ 0,95 de 0,934 a 0,847 (WIDER) y de 0,865 a 0,739 (Open Images): en Open Images, 1 de cada 4 caras detectadas quedaría con menos del 95 % cubierto.
- Para el rectángulo (pixelado) el criterio no se había fijado (solo el óvalo): lo que sigue es exploratorio. Con 0,10 la cobertura media es 0,983 / 0,971 y el área escondida baja ≈ 35 % frente a 0,25.
- Límites: (1) mide la cobertura **dado que** se detectó la cara principal (79 % de las imágenes); las que no se detectan no entran. (2) La referencia es la caja etiquetada, que no es la piel visible, y las etiquetas de WIDER y de Open Images no tienen el mismo estilo (por eso las cifras difieren entre datasets). (3) Una media de 0,95 deja pasar a muchas caras individuales por debajo; el criterio es más laxo de lo que pide la prioridad de privacidad (D2). (4) Foto fija: no mide el movimiento ni el suavizado temporal. (5) Sin decisión todavía: ver la bitácora y la pregunta al equipo.

## E39 · 2026-11-30 · Suavizar el movimiento de las cajas de la app (simulación sobre fotos reales movidas)
- Pregunta: ¿se puede reducir el temblor de la caja y el desfase con la cara sin tapar menos cara? Hoy: (1) `Seguimiento` mezcla 0,5 la caja vieja con la detección y la caja vieja está desfasada si la cara se movió; (2) cuando llega una detección, la caja salta a ella (`vivas = cajas`) aunque la detección es de ≈ 0,3 s antes; (3) `mover()` solo traslada, no sigue el cambio de tamaño.
- Cambios que se prueban (todos en `src/app_blur.py`): **V0** = el comportamiento actual. **V1** = detección cruda en `Seguimiento` (`ALFA_DET = 1`) + el objetivo se calcula como mezcla (`BETA`) de la caja que ya se está siguiendo y de la detección + la caja mostrada se acerca al objetivo en vez de saltar (`K_ACERCAR` por cuadro). **V2** = V1 + `mover()` estima también la escala con el flujo óptico (relación de dispersión de los 16 puntos).
- Método: no hay videos de caras en los datos (y no se usan videos de personas), así que se simula. Fotos fijas de `val` de la cara principal con una sola cara (WIDER y Open Images, locales) se mueven con una transformación suave conocida (traslación y escala sinusoidales alrededor de la cara; 3 velocidades) para hacer un «video» de 8 s a 20 cuadros/s; la caja verdadera se conoce por construcción. `mover()` corre de verdad (flujo óptico de OpenCV) sobre esos cuadros. La detección **no** se corre: cada 0,4 s se inventa una detección de la caja verdadera **de 0,3 s antes** (latencia de la app) con error muestreado de las detecciones reales de E38 (desfase del centro en unidades de la cara y log de la razón de tamaño, pares detector–etiqueta de `val`). Las funciones son las de la app (se importan), no copias, salvo V0, que es una copia del código actual.
- Métricas (por variante, en cuadros): cobertura de la caja verdadera por la región escondida (óvalo, margen 0,25; media y fracción ≥ 0,95), error de posición y de tamaño de la caja contra la verdadera (raíz del error cuadrático medio, en unidades de la cara), y temblor (media del valor absoluto de la segunda diferencia del centro, que quita el movimiento real suave).
- Datos y semillas: `K_ACERCAR` y `BETA` se ajustan en un conjunto de 24 secuencias (semilla 1); la comparación final V0 / V1 / V2 se hace en otras 60 secuencias (semilla 2), distintas imágenes, con los valores ya fijados. Mismas secuencias para las tres variantes. `test` no se usa.
- Criterio fijado antes de medir: se adopta un cambio solo si la cobertura media no baja más de 0,5 puntos y la fracción de cuadros con cobertura ≥ 0,95 no baja más de 1 punto frente a V0 (la privacidad no se negocia), y además el temblor o el error de posición mejoran claramente. Si una variante mejora el temblor pero pierde cobertura, se reporta y no se adopta.
- Límites declarados de antemano: es una simulación; los errores del detector se muestrean de fotos fijas y no están correlacionados en el tiempo como en una cámara real, y el movimiento es sinusoidal y de cuerpo rígido (sin giros de cabeza, sin cambios de luz ni desenfoque de movimiento). No sustituye la prueba con cámara real.
- Ajuste (24 secuencias, semilla 1; `borradores/e39-ajuste-bruto.log`): rejilla K ∈ {0,3; 0,5; 0,8} × BETA ∈ {0,3; 0,5; 0,7} sobre V2; las nueve combinaciones superan a V0 (cobertura media 0,721 → 0,783–0,802; fracción ≥ 0,95: 0,352 → 0,543–0,670). Regla de selección, escrita **después de ver la rejilla de ajuste y antes de la corrida final**: entre las combinaciones con cobertura a ≤ 0,5 puntos y fracción ≥ 0,95 a ≤ 1 punto de las mejores, la de menor temblor → **K_ACERCAR = 0,3, BETA = 0,3** (0,801 / 0,670 / temblor 0,068).
- Resultado final (60 secuencias distintas, 20 por velocidad, semilla 2, mismas secuencias para las tres variantes; `borradores/e39-bruto.log`). Cobertura media de la cara / fracción de cuadros con cobertura ≥ 0,95 / error de posición (en caras) / error de tamaño (log) / temblor:

  | Variante | Cobertura | ≥ 0,95 | Err. posición | Err. tamaño | Temblor |
  |---|---|---|---|---|---|
  | V0 (la app de antes) | 0,714 | 0,357 | 0,489 | 0,116 | 0,112 |
  | V1 (sin escala) | 0,801 | 0,665 | 0,347 | 0,132 | 0,071 |
  | **V2 (la nueva)** | **0,810** | **0,698** | **0,347** | **0,085** | **0,071** |

  Por velocidad, cobertura / fracción ≥ 0,95 de V0 → V2: lenta 0,971 / 0,801 → 0,997 / 1,000; media 0,794 / 0,234 → 0,989 / 0,959; **rápida 0,378 / 0,037 → 0,443 / 0,135**.
- Lectura con el criterio fijado de antemano: **se adopta V2** (K = 0,3, BETA = 0,3, `ALFA_DET = 1`, escala en el flujo): la cobertura y la fracción ≥ 0,95 suben (no bajan) y el temblor baja de 0,112 a 0,071 (−37 %) y el error de posición de 0,489 a 0,347. La escala importa: V1 sin ella empeora el error de tamaño frente a V0 (0,132 contra 0,116) y V2 lo baja a 0,085.
- **Lo que no se resolvió:** con la cara moviéndose rápido (≈ 2,5 anchos de cara por segundo) ninguna variante cubre bien: V2 llega a 0,443 de cobertura y solo el 13,5 % de los cuadros pasa de 0,95. La causa es la latencia de la detección (0,3 s): para cuando llega, la cara ya se movió y el flujo óptico solo corrige desde ahí. Compensar esa latencia (guardar unos cuadros y seguir la detección hasta el cuadro actual) no se hizo. En una cámara real, un movimiento brusco de cabeza puede dejar la cara a la vista durante algunos cuadros.
- Comprobación de que la app funciona entera: corrió con el detector real sobre un video sintético hecho con una foto de `val` movida, sin errores, a 18,2 cuadros/s y 267–522 ms por detección (la versión anterior: 18,3 y 259–281 ms, mismo video). Ambas versiones reportan 2 caras en ese video aunque la etiqueta tiene una: es un comportamiento que ya existía (probablemente una pista vieja que se retiene `RETENER` detecciones tras un movimiento grande, o una segunda cara no etiquetada); no se investigó.
- Límites: es una simulación. Los errores del detector se muestrean de fotos fijas (no están correlacionados en el tiempo como en una cámara) y el movimiento es sinusoidal y rígido: sin giros de cabeza, sin luz cambiante, sin desenfoque de movimiento. Las velocidades de los tres escenarios las elegí yo, sin medirlas en personas. 60 secuencias en 3 escenarios; no se hizo prueba de significancia. **No sustituye la prueba con cámara real**, que sigue pendiente de la responsable del frente 2.

## E40 · 2026-11-30 · Prueba con cámara real de los cambios de caja (E38, E39)
- Pregunta: ¿se nota en una cámara real lo que E38 y E39 midieron en foto fija y en simulación? Casos: quieta y de frente, acercarse y alejarse, mover la cabeza de lado (lento y rápido), y el pixelado con el margen nuevo de 0,10.
- Método: la responsable del frente 2 probó la app (`src/app_blur.py`, detector combinado rápido, umbral 0,1, ancho de trabajo 640 px) con la cámara de su portátil, una sola persona, una sola sesión, y anotó lo que vio. Estado reportado por la app durante la prueba: 1 cara, 18,4–18,9 cuadros/s, 101–118 ms por detección, sin errores.
- Resultado (observación a ojo, sin conteo de cuadros ni comparación con la versión anterior):
  - Quieta y de frente: la caja **no tiembla**.
  - Acercarse y alejarse despacio: la caja **crece y se encoge** con la cara.
  - Mover la cabeza de lado, lento y rápido: **no se vio la cara en ningún momento**.
  - Pixelado con margen 0,10: **no se escapó nada** (ni frente, ni mentón, ni pelo).
- Lectura: coincide con lo que predecían E38 (el rectángulo con 0,10 cubre la cara) y E39 (menos temblor, sigue el tamaño). **No confirma ni contradice** la parte más débil de E39 (movimiento brusco): no se midió la velocidad del movimiento ni se contaron cuadros, y una exposición de uno o dos cuadros a 18 cuadros/s es fácil de no ver.
- Análisis posterior (hecho **después** de ver estos resultados; no estaba en el plan de E39): la simulación suponía 0,3 s de latencia de la detección, pero la app reporta ≈ 0,1 s por detección en esta cámara. Se repitió la comparación final de E39 (mismas 60 secuencias, semilla 22, K = BETA = 0,3; `borradores/e39-latencia2-bruto.log`) con 0,1 s: V0 → V2, cobertura media 0,781 → 0,842, fracción de cuadros ≥ 0,95 0,495 → 0,803, temblor 0,097 → 0,057; en la velocidad rápida (≈ 2,5 anchos de cara por segundo), 0,467 → 0,530 de cobertura y 0,157 → 0,415 de fracción ≥ 0,95. Con 0,3 s se reproducen exactamente las cifras de E39 (control). Es decir: con una latencia más realista la mejora se mantiene o crece, y la velocidad rápida sigue siendo la zona débil de la simulación, aunque menos de lo que E39 mostró.
- Límites: una persona, una sesión, una cámara, observación subjetiva; no se probaron perfil, poca luz, gafas, ni varias personas; no se comparó A/B con la versión anterior; la latencia de 0,1 s sale del indicador de la app en esta máquina, no de una medición controlada. Los casos no probados siguen pendientes.
## E31 · 2026-11-30 · Landmarks M2: 4 puntos básicos con rasgos clásicos + regresor (Carlos)
- Pregunta: ¿un regresor clásico sobre HOG o LBP supera claramente el piso (forma media, NME 0,148, E23) en los 4 puntos básicos (centro de cada ojo, punta de la nariz, centro del labio inferior)?
- Datos: Facial Keypoints, división fija `datos/division_keypoints.csv` (train para entrenar, val para medir; **test sin tocar**). Solo las caras que tienen los 4 puntos básicos.
- Método: `src/landmarks.py comparar 1`. Rasgos: HOG 96×96 (celdas 8×8, bloques 16×16, 9 orientaciones; 4.356 valores) y LBP uniforme en 6×6 celdas (2.124 valores). Regresores: Ridge (alfa elegido con validación cruzada generalizada dentro de train), k-NN (k = 10, pesos por distancia, PCA 100) y ExtraTrees (200 árboles, hoja mínima 2, PCA 100). Variante: Ridge HOG entrenado también con el espejo horizontal (x → 95 − x, ojo izquierdo ↔ derecho). Líneas base: forma media de train y detector Haar de ojos de OpenCV (cascada clásica; nariz y boca de la forma media).
- Métrica: NME (normalizado por la distancia entre ojos de cada cara) de los 4 puntos y por punto; % de caras con error medio < 0,10; intervalo del 95 % de la mejora contra el piso (bootstrap pareado, 2.000 remuestreos); ms por cara (con rasgos). Semilla 1.
- Puerta (`estrategia-landmarks.md`): el mejor método supera claramente el piso en val, es decir, el intervalo de su mejora no incluye 0. Si no, se para en M2 y se documenta.
- Resultado (corrido por Carlos el 2026-11-30 en Windows, Python 3.13; train 4.899 caras con los 4 puntos, val 1.048; semilla 1; 261 s en total). Salida cruda: `borradores/e31-bruto.log`; resumen: `datos/landmarks_m2.txt`.

| Método | NME 4 puntos | NME ojos | NME ojo izq · ojo der · nariz · labio inf. | caras con error < 0,10 | mejora contra el piso (IC 95 %) | ms por cara |
|---|---|---|---|---|---|---|
| Piso: forma media (E23) | 0,148 | 0,113 | 0,116 · 0,109 · 0,179 · 0,186 | 0,385 | — | — |
| Haar de ojos (2 ojos en 979 de 1.048) | 0,161 | 0,140 | 0,149 · 0,130 · 0,179 · 0,186 | 0,419 | −0,018 a −0,009 | 27,3 |
| Ridge · HOG | 0,094 | 0,076 | 0,080 · 0,072 · 0,111 · 0,114 | 0,839 | +0,050 a +0,057 | 0,2 |
| Ridge · LBP | 0,098 | 0,081 | 0,086 · 0,077 · 0,111 · 0,118 | 0,832 | +0,047 a +0,053 | 0,5 |
| **Ridge · HOG+LBP** | **0,088** | **0,072** | 0,076 · 0,068 · 0,100 · 0,108 | **0,887** | **+0,056 a +0,064** | 0,7 |
| k-NN · HOG (PCA 100) | 0,101 | 0,085 | 0,090 · 0,081 · 0,111 · 0,123 | 0,783 | +0,044 a +0,049 | 0,3 |
| ExtraTrees · HOG (PCA 100) | 0,106 | 0,089 | 0,091 · 0,087 · 0,118 · 0,126 | 0,761 | +0,039 a +0,045 | 0,3 |
| Ridge · HOG + espejo | 0,098 | 0,081 | 0,084 · 0,078 · 0,114 · 0,116 | 0,825 | +0,047 a +0,053 | 0,3 |

- Lectura: (1) **Puerta de M2 superada.** Los seis métodos superan claramente el piso (ningún intervalo incluye 0). El mejor, Ridge sobre HOG+LBP, baja el NME de 0,148 a 0,088 (−41 %), y las caras con error medio < 0,10 pasan de 38,5 % a 88,7 %. (2) Juntar HOG (bordes) y LBP (textura) ayuda un poco frente a cada uno solo (0,094 y 0,098). (3) Nariz y labio inferior siguen siendo los puntos más difíciles (0,100 y 0,108), como anticipaba el piso; ahí está la mayor ganancia (de 0,18 a 0,10–0,11). (4) Los modelos lineales ganan a k-NN y a ExtraTrees sobre PCA 100; no se probó ExtraTrees sin PCA. (5) **El detector Haar de ojos es peor que el piso** (ojos 0,140 contra 0,113), aunque encuentra «dos ojos» en el 93 % de las caras: no se revisó por qué (sin mirar las imágenes no se puede decir si confunde cejas u otras zonas). (6) **El espejo no ayudó** (Ridge HOG 0,094 → 0,098). No se investigó la causa; una posibilidad no comprobada es la convención de coordenadas al voltear (x → 95 − x) o el alfa mayor que eligió la validación cruzada (10.000 contra 3.162).
- Incidente: en Windows el script terminó con un error al escribir `datos/landmarks_m2.txt` (la codificación predeterminada cp1252 no guarda «→»). El modelo ya estaba guardado y las cifras completas están en la consola; `datos/landmarks_m2.txt` se copió de esa salida. Se corrigió el script (`encoding="utf-8"`). Las cifras no cambian.
- Siguiente: M3 (los 15 puntos) con Ridge sobre HOG+LBP como punto de partida. Puerta de M3: ser mejor que este resultado en los 4 puntos comunes.
- Límites: el mejor método se elige mirando val (6 comparaciones: optimismo pequeño); caras frontales recortadas de 96×96, no cámara; una sola semilla.

## E32 · 2026-11-30 · Landmarks M3: los 15 puntos (Carlos)
- Pregunta: ¿se pueden predecir los 15 puntos de Facial Keypoints con visión clásica, y algún método es mejor que M2 (E31, NME 0,088) en los 4 puntos básicos?
- Datos: Facial Keypoints, división fija `datos/division_keypoints.csv` (train para entrenar, val para medir; **test sin tocar**). Solo ≈ 2.140 caras tienen los 15 puntos; los 4 básicos están en ≈ 7.000 (E23).
- Método: `src/landmarks_m3.py comparar 1`. Rasgos de M2 (HOG + LBP uniforme). Ridge con el alfa elegido dejando uno fuera en forma cerrada (lo mismo que hace RidgeCV; comprobado contra reentrenar sin cada fila). Se comparan: (1) un Ridge por punto, cada uno con las caras que tienen ese punto; (2) un solo Ridge para los 15 puntos con las caras completas; (3) PCA de la forma con las caras completas (k = menor número de componentes con ≥ 95 % de la varianza en train) y Ridge sobre los coeficientes; (4) el Ridge por punto + 1 y 2 pasos de refinamiento local: HOG de un parche de 32×32 alrededor de cada punto → corrección de ese punto, entrenado con las posiciones del paso anterior predichas dejando uno fuera. Referencias: forma media (piso) y M2 reentrenado igual que en E31.
- Métrica: NME de los 15 puntos sobre las caras de val completas; NME de los 4 básicos sobre las caras de val que los tienen; NME por punto; % de caras completas con error < 0,10; RMSE en píxeles; ms por cara. Intervalo del 95 % de la mejora contra M2 en los 4 básicos (bootstrap pareado, 2.000 remuestreos). Semilla 1. No hay separación por tamaño de cara: todas son recortes de 96×96.
- Puerta (`estrategia-landmarks.md`): el mejor método por NME de los 15 puntos es mejor que M2 en los 4 básicos (el intervalo de la mejora no incluye 0). Si no, se para en M3 y se documenta.
- Resultado (corrido por Carlos el 2026-11-30 en Windows, Python 3.13; train 4.935 caras, 1.508 con los 15 puntos; val 1.057, 321 completas y 1.048 con los 4 básicos; semilla 1; 156 s). Salida cruda: `borradores/e32-bruto.log`; resumen completo, con el NME de cada uno de los 15 puntos: `datos/landmarks_m3.txt`.

| Método | NME 15 puntos (321 caras completas) | NME 4 básicos (1.048 caras) | mejora en los 4 básicos contra M2 (IC 95 %) | caras completas con error < 0,10 | RMSE px | ms por cara |
|---|---|---|---|---|---|---|
| Piso: forma media | 0,104 | 0,148 | −0,063 a −0,056 | 0,583 | 3,91 | — |
| M2: Ridge · HOG+LBP, 4 puntos (E31) | — | 0,088 | — | — | — | 0,7 |
| Ridge por punto | 0,046 | 0,088 | −0,001 a +0,000 | 0,944 | 2,45 | 1,0 |
| Ridge, solo caras completas | **0,041** | 0,121 | −0,035 a −0,030 | 0,956 | 3,07 | 0,7 |
| PCA de la forma (12 componentes, 95,3 %) | 0,044 | 0,120 | −0,035 a −0,029 | 0,953 | 3,07 | 0,7 |
| Ridge por punto + 1 paso de refinamiento | 0,042 | **0,082** | **+0,005 a +0,007** | **0,960** | 2,32 | 1,7 |
| Ridge por punto + 2 pasos de refinamiento | 0,042 | 0,082 | +0,005 a +0,007 | 0,960 | 2,31 | 2,3 |

NME por punto (selección; cada punto sobre las caras de val que lo tienen):

| Punto (caras en val) | Piso | Ridge por punto | Solo caras completas | Por punto + 1 paso |
|---|---|---|---|---|
| Ojo izquierdo, centro (1.056) | 0,118 | 0,078 | 0,089 | 0,071 |
| Ojo derecho, centro (1.056) | 0,111 | 0,071 | 0,079 | 0,065 |
| Punta de la nariz (1.057) | 0,181 | 0,102 | 0,190 | 0,096 |
| Labio inferior, centro (1.050) | 0,186 | 0,108 | 0,131 | 0,103 |
| Esquinas internas de los ojos (338) | 0,067 · 0,066 | 0,033 · 0,035 | 0,030 · 0,032 | 0,031 · 0,032 |
| Extremos de las cejas (332–338) | 0,095–0,114 | 0,050–0,055 | 0,047–0,053 | 0,047–0,052 |
| Esquinas de la boca (338–339) | 0,133 · 0,135 | 0,052 · 0,053 | 0,051 · 0,053 | 0,042 · 0,042 |

- **Puerta de M3, según la regla registrada antes de correr: NO.** La regla escoge el método con menor NME en los 15 puntos: «Ridge, solo caras completas» (0,041). En los 4 básicos ese método da 0,121 contra 0,088 de M2 (la mejora va de −0,035 a −0,030): es peor.
- Lectura: (1) Los cinco métodos superan con amplitud el piso en los 15 puntos (0,104 → 0,041–0,046). (2) Los modelos entrenados solo con las 1.508 caras completas ganan un poco en los 11 puntos que solo tienen esas caras, pero pierden mucho en los 4 básicos sobre todas las caras; lo peor es la nariz (0,190, peor que el piso: 0,181). Las caras completas parecen ser un subconjunto distinto del resto: el piso da 0,104 sobre ellas y 0,148 en los 4 básicos sobre todas. Esto es una lectura de las cifras; no se revisaron las imágenes. (3) PCA de la forma no mejora al modelo directo (0,044 contra 0,041). (4) El Ridge por punto reproduce exactamente a M2 en los 4 básicos (0,088), como se esperaba: es una buena comprobación del script. (5) **Un paso de refinamiento local mejora a M2 en los 4 básicos** (0,082; la mejora va de +0,005 a +0,007) y queda a 0,001 del mejor en los 15 puntos (0,042 contra 0,041; no se midió el intervalo de esa diferencia). Lo que más mejora son las esquinas de la boca (0,052 → 0,042). El segundo paso no aporta nada.
- **Advertencia (protocolo):** el refinamiento de 1 paso se identificó como la mejor opción *después* de mirar val. Si se adopta, es una elección posterior a la prueba y se declara así; la confirmación honesta sería `test`, una sola vez, al final del proyecto. La regla de selección registrada (NME de los 15 puntos sobre 321 caras) no miraba la misma población que la puerta (4 básicos sobre 1.048 caras): fue un error de diseño del experimento.
- Modelo guardado por `comparar`: «Ridge, solo caras completas» (el que escogió la regla). **Decisión: D19** (aprobada por Carlos, 2026-11-30): se adopta el Ridge por punto + 1 paso de refinamiento, declarado como elección posterior a ver val. Se guarda con el comando nuevo `landmarks_m3.py entrenar 1 1`, que no elige nada y repite la medición en val solo como comprobación.
- Arreglo del script después de E32: el modelo se guardaba con la clase `__main__.RidgeLOO`, que no se puede cargar desde otro script (M4). Ahora se guarda como `landmarks_m3.RidgeLOO`. Las cifras de E32 no cambian; el `.pkl` de esa corrida hay que regenerarlo con `entrenar`.
- Límites: el mejor se elige mirando val (5 métodos: optimismo pequeño); los 11 puntos no básicos solo tienen ≈ 1.500 caras de entrenamiento y ≈ 320 de validación; caras frontales recortadas, no cámara; una sola semilla.

## E41 · 2026-11-30 · Fuentes nuevas: cascada LBP propia y dlib girado ±30° (D21) — plan, antes de correr
- **Pregunta:** ¿las fuentes `lbp_propia` y dlib a ±30° suben el recall de la cara principal de la versión rápida en ≥ 2 puntos en WIDER y en Open Images, sin subir más de 0,1 s por imagen y con ≤ 0,35 falsos positivos por imagen?
- **Datos:** cascada: `partir_train()` partes 1 y 2 (semilla 1), positivos = caras ≥ 0,8 × 48 px a 800 px de ancho y su espejo, negativos = ventanas con IoU ≤ 0,1 a toda cara y, desde la etapa 2, las que pasan las etapas anteriores. Segundo paso: el caché de `ablacion_fusion.py` (2.000 imágenes del «resto», semilla 1), copiado a `datos/cache_fusion_e31.pkl` antes de agregar fuentes. Medición: **validación completa** de la cara principal (804 WIDER + 1.549 Open Images). `test`, `WIDER_val` y FDDB no se tocan.
- **Variantes** (todas con rasgos extra y corrección de cajas, umbral 0,1 y 0,2 como referencia): base rápida (`fusion_rapido.pkl`, se vuelve a medir en esta máquina), base reentrenada, + LBP, + giros ±30°, + ambos; método simple: dlib ×0. Además: techo de candidatas y caras principales que solo encuentra cada fuente nueva.
- **Métricas, por dataset:** recall de la cara principal (IoU ≥ 0,5), falsos positivos por imagen, precisión, recall de caras secundarias ≥ 48 px y por tamaño, segundos por imagen en un solo proceso. Regla D1 (`evaluar_caras.py` con `DIVISION_EVAL=val`, 300 imágenes, semilla 2) para la base, la ganadora y dlib ×1: **no se compara con E7 ni E11**, porque `evaluar_caras.py` tomaba su muestra de todo WIDER, incluidas `train` y `test` (hallazgo de este trabajo; el filtro por división es opcional y sin él la muestra no cambia).
- **Elección:** solo cuentan las variantes que cumplen la meta en los dos datasets; gana la de mayor recall medio; si dos están a menos de 1,5 puntos, la más rápida. `datos/correccion_cajas.json` se copia antes de `correccion` y se compara después.
- **Máquina:** i5-10300H (4 núcleos), solo CPU, ≤ 3 procesos con prioridad baja; entrenamiento de la cascada con un máximo de 3 h (si se corta, se reporta la etapa alcanzada).
- **Comprobaciones del código (2026-11-30, sin datos reales en esta máquina; imágenes sintéticas en una carpeta temporal, no son una medición):**
  - Los códigos LBP salen iguales por los dos caminos (parche suelto en el entrenamiento y ventana dentro de la imagen de pirámide en la detección): 50 ventanas × 88 rasgos.
  - `entrenar` de punta a punta con 200 escenas sintéticas y `partir_train` reemplazado: mina negativos con 3 procesos, guarda después de cada etapa, termina cuando no hay negativos suficientes y, con un límite de 11 s, descarta la etapa a medias y deja las 2 completas (`cortado: True`).
  - `detectar`: JSON y código 0 con una imagen de 4 canales; lista vacía con una de 16×16; código 2 si la imagen no existe; código 1 si falta el modelo.
  - **Modelos viejos sin cambio:** el código nuevo da las mismas candidatas, grupos, rasgos y cajas finales que el de `main` en 40 escenas (11 fuentes viejas), con OpenCV en un hilo. Con varios hilos, 4 de 40 difieren en el orden de las candidatas **también entre dos corridas del código viejo** (hallazgo, abajo); las cajas finales, 40/40 iguales.
  - Un modelo que pide `lbp_propia` sin `modelos/cascada_lbp.pkl` falla al cargar con el mensaje de cómo entrenarla, y la app arranca con Haar y el `AVISO`.
  - `evaluar_caras.py` con `DIVISION_EVAL=val` usa solo las imágenes de `val` del CSV (12 de 80 en la prueba); con `test` se niega.
- **Hallazgos (fuera del alcance de E41, sin arreglar salvo el 1):**
  1. En Windows, `evaluar_caras.py` no encontraba ninguna etiqueta (`glob` devuelve `\` y el script reemplaza `/images/`): con la versión de `main` usa **0 imágenes**. Arreglado normalizando las rutas (en Mac no cambia nada).
  2. Con OpenCV en varios hilos, Haar puede devolver sus cajas en distinto orden entre corridas; como `agrupar` es voraz, los grupos intermedios pueden variar un poco. Ya pasaba antes; las cifras de E14–E20 pueden tener esa pequeña variación.
  3. `evaluar_principal.py` abría tantos procesos como núcleos (8 aquí; AGENTS.md pide ≤ 3): se añadió `PROCESOS_EVAL` (sin la variable, igual que antes).
  4. En una consola de Windows con cp932 los scripts que imprimen tildes fallan; se corren con `PYTHONIOENCODING=utf-8` (`cascada_lbp.py` ya lo arregla solo).
- **Bloqueo (resuelto el mismo día):** esta máquina no tiene `entradas/` ni `modelos/` (ni token de Kaggle): para entrenar la cascada y medir hacen falta los datasets y los modelos base (`hogsvm_cara.npz`, `fusion_rapido.pkl` y el caché de `ablacion_fusion.py`).
- **Avance (2026-11-30):**
  - Datos bajados con Kaggle: `wider-yolo` y `faces-openimages` coinciden con `datos/hashes_datos.json` (25.760 y 50.199 archivos). `hashes_datos.py verificar` no sirve en Windows (rutas con `\` y exige los cinco datasets); se comprobó con el mismo algoritmo y rutas con `/`.
  - Modelos base reconstruidos con la receta de la guía (log: `borradores/e41-base.log`): HOG+SVM propio (`hog_svm_cara entrenar 3000 1500 2 1`, 7.580 positivos, 54.318 negativos, 9 min); caché de `ablacion_fusion.py cache 1000` (2.000 de entrenamiento + 2.353 de validación, sin `lbp_propia` y con los giros de ±30°, 3 h 05 min); `fusion_rapido.pkl` reentrenado (165 árboles, 31.023 grupos). **Ojo:** este `fusion_rapido.pkl` es el de esta máquina, no el de la tabla de AGENTS.md §6a; por eso la base se vuelve a medir.
  - Prueba de la cascada con 3 etapas (log: `borradores/e41-cascada-prueba.log`): 8.000 positivos, 13/18/20 débiles por etapa, acierto ≥ 0,995 y falsas ≈ 0,5 en cada una; tasa de falsas acumulada medida al minar 0,443 tras 1 etapa y 0,229 tras 2. Unos 5–6 min por etapa (dominados por el minado). Con eso se lanzó el entrenamiento completo (20 etapas como máximo, 3 h; log `borradores/e41-cascada.log`).
- **Cascada completa (2026-11-30, log `borradores/e41-cascada.log`):** 18 de 20 etapas, 516 débiles, 2 h 58 min. En la etapa 19 ya no quedaban negativos difíciles suficientes en las 4.500 imágenes (8.522 de 14.636), y el límite de 3 h la cortó mientras minaba; queda marcada `cortado: True`. Cada etapa: acierto ≥ 0,995 y falsas 0,46–0,50. Tasa de falsas acumulada medida al minar tras 18 etapas: 2,7e-05.
- **Problema de velocidad (30 imágenes de `val`, un proceso; muestra chica, solo orientativa):** la cascada en Python/numpy tarda **2,04 s por imagen** con cara mínima de 40 px (216.522 ventanas a 800 px de ancho; la pirámide cuesta 0,05 s y el resto es evaluar la cascada). Encuentra la cara principal en 27 de 30. Con cara mínima de 64 px: 0,69 s y 28/30; con 80 px: 0,41 s y 29/30. **Ninguna configuración cumple la meta de +0,1 s por imagen.** (Las filas con paso 3 del log de prueba no valen: `detectar` siguió usando paso 2.) Se para aquí hasta decidir cómo seguir.
- **Velocidad de la base en esta máquina (mismas 30 imágenes de `val`):** `fusion_rapido.pkl` (umbral 0,1) tarda **1,89 s por imagen** con OpenCV en un hilo y la imagen a 800 px (como se miden las fuentes), y encuentra la principal en 28/30. Con 4 hilos de OpenCV y 640 px, como trabaja la app, tarda 0,69 s. dlib ×0 tarda 0,063 s y encuentra 24/30. Por fuente (un hilo, 800 px): dlib 0,27; haar 0,36; hogsvm 0,36; haar_perfil 0,99 s. Los 0,34 s de AGENTS.md §6a se midieron en otra máquina, así que la meta de «+0,1 s» se escribió contra una cifra que aquí no se reproduce.
- **Aceleración, paso 1: numpy en bloque (mismo modelo).** Mientras siga viva más del 20 % de las ventanas (`DENSO_MIN`), cada etapa se evalúa sobre toda la cuadrícula de cada nivel: sumas de bloque precalculadas por tamaño y nivel, cortes con paso y `packbits`. Después se sigue ventana por ventana. Las etapas superadas y los márgenes salen **idénticos bit a bit** en 30/30 imágenes de `val`. Es entre 2 y 3 veces más rápido (en un hilo, la cascada pasa de 2,4–3,5 a 1,1–1,5 s con cara mínima de 40 px, y `detectar` con 80 px tarda 0,36–0,43 s). Los tiempos de esta máquina varían ±20 % entre corridas porque hay otros procesos. Sigue sin cumplir +0,1 s; también acelera el minado del entrenamiento.
- **Aceleración, paso 2 (prueba de concepto, no es un modelo para usar):** el motor de cascadas LBP de OpenCV (C++) solo acepta clasificadores débiles de **dos hojas** (un subconjunto de los 256 códigos va a una hoja y el resto a la otra), no tablas de 256 valores. Para probarlo se redujo a la fuerza la cascada entrenada a dos hojas y se exportó al XML de OpenCV.
  - **Exportación correcta:** en un mismo nivel, OpenCV y la evaluación en Python del mismo modelo reducido eligen las mismas ventanas (10/10 imágenes idénticas). El orden de los bits LBP de `_codigo` coincide con el de OpenCV.
  - **Velocidad** (30 imágenes, `detectMultiScale3`, sin agrupar), en un hilo / con 4 hilos: ventana mínima de 50 px (cara de 40) 0,25 / 0,13 s; 80 px 0,091 / 0,039 s; 100 px (cara de 80) 0,056 / 0,027 s.
  - **Cifra optimista:** el modelo reducido rechaza más que uno entrenado así de origen (tras 1 etapa sigue vivo el 29 % frente al 51 %; tras 3, el 3,4 % frente al 15 %). Uno bien entrenado sería algo más lento.
  - **Conclusión:** solo una cascada entrenada desde el principio con clasificadores de dos hojas, exportada a OpenCV y usada con cara mínima de unos 80 px puede quedar cerca de +0,1 s. Eso cambia D21 (tipo de clasificador débil y cara mínima) y obliga a reentrenar (unas 3 h).
- **Medición sin reentrenar (plan, antes de correr; pedido por el equipo para comparar opciones con métricas):** la cascada actual (18 etapas) se suma como fuente `lbp_propia` con cara mínima de 40 y de 80 px (`LBP_MIN_CARA`), cada una en su copia del caché (`datos/cache_fusion_e31_lbp40.pkl` y `…lbp80.pkl`). Corrección de cajas: se calcula sobre el entrenamiento del caché, pero solo se agregan las filas de las fuentes nuevas; las viejas quedan como las de `datos/correccion_cajas.json`, que al final se restaura, y se anota cuánto cambiarían. Variantes medidas con `ablacion_fusion.py medir` en la validación completa (umbrales 0,1 y 0,2): base reentrenada, + giros ±30°, + LBP, + LBP + giros, y dlib solo. Log: `borradores/e41-medir.log`. `test` sin tocar.
- **Resultado de la medición sin reentrenar (2026-11-30, log `borradores/e41-medir.log`; validación completa 804 WIDER + 1.549 Open Images; recall de la cara principal / falsos positivos por imagen; margen ≈ ±1,5 puntos).** Umbral 0,1 (el de la app):

  | Variante | WIDER | Open Images | Tiempo extra (1 hilo, 800 px, 30 img) |
  |---|---|---|---|
  | Base reentrenada | 0,786 / 0,32 | 0,789 / 0,29 | — (base 1,89 s) |
  | + giros ±30° | 0,810 / 0,29 | 0,808 / 0,29 | +0,58 s |
  | + LBP 40 px | 0,795 / 0,33 | 0,795 / 0,33 | +1,10 s |
  | + LBP 80 px | 0,803 / 0,33 | 0,793 / 0,33 | +0,29 s |
  | + LBP 40 + giros | 0,813 / 0,30 | 0,810 / 0,29 | +1,68 s |
  | + LBP 80 + giros | 0,817 / 0,32 | 0,811 / 0,31 | +0,87 s |
  | dlib solo + segundo paso | 0,733 / 0,29 | 0,717 / 0,29 | — |

  Umbral 0,2: base 0,779 / 0,19 y 0,778 / 0,19; + giros 0,797 / 0,15 y 0,795 / 0,17; + LBP 40 0,782 y 0,782; + LBP 80 0,791 y 0,780; + LBP 40 + giros 0,801 y 0,799; + LBP 80 + giros 0,795 y 0,795.
  - Lectura: los giros de ±30° suben 2,4 y 1,9 puntos, y además bajan los falsos positivos. La cascada sola sube 0,6–1,7 puntos, dentro o al borde del margen. Sumada a los giros agrega 0,2–0,7 puntos más, lo que no se distingue del azar. **Ninguna variante cumple el tiempo de +0,1 s**: tampoco los giros (+0,58 s).
  - Corrección de cajas: recalculadas en este caché, las filas viejas no cambian (`hogsvm` difiere 0,0001). Filas nuevas: `dlib_rot_mas30` [-0,0121, 0,0603, 1,0675, 0,8085], `dlib_rot_menos30` [-0,0009, 0,0623, 1,064, 0,8089], `lbp_propia` 40 px [-0,0013, -0,0082, 1,2536, 0,9409] y 80 px [-0,001, -0,0099, 1,2674, 0,9531]. `datos/correccion_cajas.json` quedó restaurado.
  - Las horas de las líneas «===» del log dentro de los bucles son la del inicio del bucle (`%time%` en un bloque `for`); las duraciones verdaderas son las de las líneas de `agregar`.
  - La base reentrenada (0,786 / 0,789) coincide, dentro del margen, con la de AGENTS.md §6a (0,784 / 0,788): reconstruir los modelos en esta máquina reprodujo las cifras.
- **Comprobación de punta a punta del modelo elegido (D22), 2026-12-01, log `borradores/e41-final-val.log`:** `evaluar_principal.py val 5000 1` (validación completa, con el detector real y no con el caché; 3 procesos de prioridad baja, así que los segundos son con competencia entre ellos y no se comparan con los de un hilo), umbral 0,1:

  | Modelo | Recall principal W / OI | FP por imagen W / OI | Precisión W / OI | Secundarias 48–96 px W / OI | Secundarias ≥ 96 px W / OI | s/imagen (3 procesos) |
  |---|---|---|---|---|---|---|
  | `fusion_rapido.pkl` (base) | 0,787 / 0,787 | 0,31 / 0,31 | 0,776 / 0,788 | 0,567 / 0,459 | 0,732 / 0,741 | 3,20 |
  | `fusion_lbp_giros30.pkl` | **0,812 / 0,813** | 0,31 / 0,30 | 0,781 / 0,792 | 0,582 / 0,449 | 0,743 / 0,743 | 4,91 (+53 %) |

  Coincide con la medición sobre el caché (0,817 / 0,811), dentro del margen.
- **Resultado:** gana «LBP 80 px + giros ±30°»: +2,5 puntos en WIDER y +2,6 en Open Images, con los mismos falsos positivos. **Cumple la meta de recall de D21 y no cumple la de tiempo** (+0,87 s en un hilo, alrededor de +50 %). El equipo eligió priorizar la métrica (D22) y pasa a ser el modelo de la app. La mayor parte de la mejora viene de los giros; lo que agrega la cascada está dentro del margen. `test`, `WIDER_val` y FDDB siguen sin tocar.

## E42 · 2026-11-29 · Candidatas y verificación de desenfoque

- Pregunta: ¿sumar las cajas de desenfoque de las reglas y verificar la caída de nitidez en el contorno recupera zonas con menos falsas alarmas?
- Método: comparar el combinado E29, el combinado con verificación de desenfoque y el combinado con verificación más candidatas de reglas. La verificación compara la energía del Laplaciano en bandas dentro y fuera de la caja, exige respaldo en varios lados y usa dos escalas de suavizado.
- Datos: v2 de cuatro tipos, validación generada con semilla 2. Calibración en las primeras 150 imágenes y comprobación en las siguientes 150, con el umbral congelado. No se usa test.
- Métricas: localización a IoU ≥ 0,5, aciertos de ubicación y tipo por clase, falsas por imagen y fotos naturales con alarma. Se informa por separado si cada desenfoque carece de caja con IoU suficiente o tiene una caja con otro tipo.
- Resultado (Windows, OpenCV 4.10.0, scikit-learn 1.9.1 y predicción en un hilo): se reprodujo E29 en las 150 imágenes de comprobación, con 158/242 zonas localizadas, 106 falsas, precisión 0,598, tipo correcto 0,962 y alarma en 7/45 fotos sin edición. De los 62 desenfoques, 24 tuvieron caja con IoU ≥ 0,5 y 21 también tuvieron el tipo correcto.
- Verificación sola, umbral 0 elegido en calibración: en comprobación, desenfoques localizados 23/62, tipo correcto 20/62, cajas falsas 101 (0,673 por imagen, frente a 0,707), de las cuales 11 fueron etiquetadas como desenfoque (antes 16). Hubo alarma en las mismas 7/45 fotos sin editar.
- Verificación más rescate: ningún umbral pasó el criterio en calibración. Las fotos sin edición con alarma fueron 10–12 según el umbral, frente a 9 en la base. No se probó esta variante en la partición de comprobación.
- Diagnóstico y decisión de integración: de los 41 desenfoques sin acierto completo en la base, 38 quedaron sin caja emparejada y 3 tuvieron otro tipo. Entre óvalos, 7/26 tuvieron ubicación y tipo correctos, frente a 14/36 en rectángulos. Tapado concentró 71 de las 106 cajas falsas. El filtro solo intercambia un desenfoque correcto por cinco falsas menos y el rescate no pasó calibración. Las variantes quedan como experimento. El siguiente ensayo debe medir la cobertura de candidatas ovaladas y estudiar por separado las falsas cajas de tapado.
- Límites: el paquete contiene 600 imágenes y los orígenes registrados apuntan a WIDER. E42 usa 300 imágenes de una sola semilla. Sin prueba con otra semilla ni evaluación final. Salida cruda: `borradores/e42-bruto.log`.

### Ejecutar E42 en PowerShell

Con las imágenes de validación v2 y el modelo local de cuatro tipos indicados en [la guía de reproducción](guia-reproducir.md), correr desde la raíz:

```powershell
python src/experimento_desenfoque.py
```

El informe JSON muestra los resultados del revisor combinado original y de las dos variantes. En cada variante se elige el umbral que más desenfoques localiza y etiqueta correctamente en las primeras 150 imágenes, sujeto a que no suban ni las cajas falsas ni las fotos limpias con alarma. El desempate favorece menos cajas falsas. Si ninguna configuración pasa, el umbral queda en `null`. En las siguientes 150 imágenes se aplica el umbral elegido una sola vez. Evaluar el resultado por clase y por forma antes de integrar un cambio en la app.

## E43 · 2026-11-29 · Diagnóstico exploratorio de falsas cajas de tapado

- Datos: primeras 150 imágenes de validación v2 del paquete verificado en E42. Las 300 últimas quedan reservadas.
- Método: registrar cada caja del combinado, distinguir si provino de las reglas o del bosque y emparejar a IoU ≥ 0,5. Para las cajas de tapado se midió la segunda mayor diferencia absoluta de medianas en bandas de 6 px, interior y exterior, en el tramo central de los cuatro lados.
- Base: 35 tapados bien localizados y etiquetados; 147 falsas en total, 94 como tapado. De esas 94, 77 fueron del bosque (66 sin solape sustancial y 11 con solape parcial con un tapado real); 17 salieron de las reglas (13 sin solape sustancial y 4 con solape parcial con un pixelado real). Solape sustancial significa IoU ≥ 0,1 para este diagnóstico.
- Resultado exploratorio: exigir al menos 5 niveles de gris en el segundo lado con mayor contraste en todas las cajas de tapado redujo las falsas de tapado de 94 a 17 y las alarmas en fotos limpias de 9 a 4, pero perdió 14 de 35 aciertos de tapado. Incluso un corte de 1 nivel perdió 11 aciertos. Aplicar un corte de 10 solo a cajas de las reglas conservó los 35 aciertos y quitó una falsa. Son resultados sobre las fotos usadas para explorar los umbrales.
- Conclusión: priorizar las cajas de tapado del bosque, pero considerar una señal que también acepte tapados reales cuyo contraste no acompaña a los lados de la caja, como puede ocurrir con óvalos. El filtro directo queda descartado por la pérdida de aciertos. No se integraron cambios ni se usó la reserva.

## E44 · 2026-11-29 · Contraste en contorno ovalado para tapado

- Pregunta: ¿comparar bandas a ambos lados de un contorno elíptico permite rechazar falsas cajas de tapado del bosque conservando los aciertos?
- Protocolo: comparar el contraste rectangular de E43 con un contraste elíptico a distintas escalas de la caja, tomando el mejor respaldo de ambos. Calibrar sobre las primeras 150 fotos. Solo se evalúa en las últimas 300 si, en calibración, conserva los aciertos de tapado y reduce falsas sin aumentar las fotos sin edición con alarma.

- Extensión exploratoria tras el barrido inicial: si el contorno carece de contraste, se permite que una confianza alta del clasificador de tipo respalde la caja. Se calibra este segundo umbral en las mismas 150 fotos y se mantiene el criterio de paso a la reserva.

- Calibración: con contorno solo, el umbral más bajo (0,01) perdió un tapado correcto. Con el respaldo de confianza, se eligieron contorno ≥ 0,01 o confianza de tipo ≥ 0,95. Se conservaron 35 tapados correctos y bajaron las falsas de 147 a 82 y las fotos limpias con alarma de 9 a 6.
- Comprobación: últimas 300 fotos (301–600), con el criterio congelado. Falsas totales 220 → 159 (0,733 → 0,530 por foto), falsas de tapado 128 → 67, fotos limpias con alarma 23/116 → 13/116. Tapados bien localizados y etiquetados 74/112 → 73/112. Desenfoque 46/109, pixelado 83/102 y ruido 86/110 en ambas variantes.
- Conclusión: el cambio reduce falsas alarmas con un costo de un tapado correcto en la reserva. Queda como candidato de evaluación. La app tiene un paso de unión y puede reescalar fotos grandes, por lo que las cifras corresponden al combinado evaluado y falta confirmar el efecto en el flujo de la app y con otra semilla.
- Reproducción: desde la raíz, `python src/experimento_tapado.py` con los datos y modelo de E42. Salida cruda en `borradores/e44-bruto.log`.

### Diagnóstico de candidatas de desenfoque en calibración

Con las mismas 150 fotos y buscando la mejor coincidencia por etiqueta real (sin emparejamiento exclusivo), 14 de 22 desenfoques ovalados quedaron sin ninguna caja con IoU ≥ 0,1. Otros dos solo tuvieron coincidencia parcial (0,1 ≤ IoU < 0,5) y seis tuvieron caja de desenfoque con IoU ≥ 0,5. En rectángulos, de 39 casos hubo 15 sin solape sustancial, nueve parciales, cinco con caja de otro tipo a IoU ≥ 0,5 y diez con caja de desenfoque a IoU ≥ 0,5. En esta muestra, el problema dominante en óvalos fue que el combinado no propuso una caja cercana.

## E45 · 2026-11-29 · Candidatas multiescala para desenfoque

- Pregunta: ¿se recuperan desenfoques ovalados usando componentes de baja nitidez a varias escalas, sin exigir el relleno rectangular de las reglas actuales?
- Exploración: mapear la caída local de energía del Laplaciano, agrupar las zonas de baja nitidez, medir consistencia del contraste centro-contorno y añadir cajas sin duplicar las del revisor. Usar las primeras 150 fotos del paquete y el combinado como referencia. Solo pasar a otra partición si aumentan los desenfoques correctos sin aumentar las falsas ni las fotos limpias con alarma.

- Extensión exploratoria en calibración: verificar las candidatas con el bosque de tipo ya entrenado, usando como segundo corte su probabilidad de desenfoque. El resto de detecciones conserva su orden y prioridad.

- Tras calibración se congela respaldo ≥ 4 y probabilidad de desenfoque ≥ 0,8. Entre los cortes empatados se eligió el primer par del barrido. Comparar los cambios en las últimas 300 fotos, previamente utilizadas en E44 para tapado, con predicción pareada solo donde pueda aparecer una candidata nueva. Fuera de esas fotos el cambio es cero por construcción. Esta comprobación es sobre la misma semilla.

- Resultado de calibración: las propuestas geométricas cubrieron 9 de 16 óvalos sin caja a IoU ≥ 0,5 y 10 de 24 rectángulos sin caja. La cobertura ignora filtros y duplicados. En el barrido geométrico el corte 5 sumó un acierto y una falsa. Con el clasificador y el par congelado se pasó de 16 a 17 desenfoques correctos, con 147 falsas y nueve fotos limpias con alarma en ambos casos.
- Resultado en las 300 fotos de comprobación: seis cambiaron. Cuatro candidatas nuevas acertaron (todas ovaladas) y dos fueron falsas, sin alarmas nuevas en fotos limpias. Sumado a la base de E44, equivale a 46 → 50 de 109 desenfoques bien ubicados y etiquetados y 220 → 222 falsas totales. La variante de tapado E44 se midió por separado, por lo que no se suman sus resultados para inferir una métrica conjunta.
- Conclusión: se recuperaron óvalos, con un costo de dos falsas cajas. El cambio queda experimental y requiere otra semilla antes de considerarlo confirmado.
- Reproducción: `python src/experimento_candidatas_desenfoque.py` y `python src/experimento_candidatas_desenfoque.py --comprobar`. Datos y modelo de E42. Salida cruda en `borradores/e45-bruto.log`.

## E46 · 2026-11-29 · Revisor con las dos variantes

- Pregunta: ¿aplicar el filtro de tapado de E44 y añadir las candidatas de E45 recupera desenfoques y reduce las falsas alarmas en la misma corrida?
- Protocolo: combinado base a 0,95 frente a la variante conjunta en las imágenes 301–600. Primero se verifica el tapado del bosque con contorno ≥ 0,01 o confianza ≥ 0,95; luego se añaden cajas de desenfoque con respaldo ≥ 4, probabilidad ≥ 0,8 e IoU < 0,3 con las cajas aceptadas. Ambos cortes se congelaron en sus experimentos. La muestra ya se usó en E44 y E45, por lo que falta otra semilla para confirmar generalización.

- Prueba complementaria de semilla 37: reutilizar únicamente las fotos sin ediciones de las últimas 300 que tengan una caja facial anotada. Barajar sin reemplazo; aplicar un desenfoque a las primeras 35 y un tapado a las siguientes 35, con forma, intensidad y margen sorteados. Conservar el resto limpias. Usar las ediciones de la app, codificar las editadas en JPEG y evaluar los mismos cortes. Esto prueba otras alteraciones sobre escenas conocidas y no sustituye una validación con escenas nuevas.

- Resultado con semilla 37: 116 imágenes (35 con desenfoque, 35 con tapado y 46 intactas). Falsas totales 82 → 45 (0,707 → 0,388 por imagen), falsas de tapado 56 → 19, fotos limpias con alarma 9/46 → 5/46. Desenfoques correctos 16/35 en ambas variantes; tapados correctos 23/35 → 22/35. Esta prueba respalda la reducción de falsas y no reproduce una ganancia de desenfoque.

- Resultado en las 300 fotos: desenfoques bien localizados y etiquetados 46/109 → 50/109; los aciertos nuevos fueron cuatro ovalados (19/46 → 23/46). Cajas falsas totales 220 → 161 (0,733 → 0,537 por foto); falsas de tapado 128 → 67, falsas de desenfoque 32 → 34. Fotos limpias con alarma 23/116 → 13/116. Tapados correctos 74/112 → 73/112. Pixelado (83/102) y ruido (86/110) conservaron sus aciertos.
- Interpretación: la variante conjunta logró ambos objetivos en las 300 fotos. La reducción de cajas falsas volvió a aparecer con ediciones nuevas de semilla 37, pero en esa prueba la recuperación de desenfoques fue nula. Queda pendiente validar con escenas nuevas y por el flujo de la app, que puede reescalar y unir cajas.
- Reproducción desde la raíz: `python src/experimento_revisor_conjunto.py` y `python src/experimento_revisor_conjunto.py --segunda-semilla`. Salida cruda en `borradores/e46-bruto.log`.

## E47 · 2026-11-29 · Variante experimental en Reconocer transformación

- Protocolo: habilitar E46 mediante `--revisor-experimental` y comparar el flujo de reconocimiento con unión de cajas en 60 fotos (una de cada cinco desde la 301), con cortes de E46 congelados. Además ejecutar una prueba técnica a 1920 px para comprobar que las cajas vuelven a las coordenadas originales. Esta muestra reutiliza escenas de E46.

- Resultados: cajas falsas 44 → 26 (0,733 → 0,433 por foto) y fotos limpias con alarma 1/23 → 0/23. Los aciertos por tipo fueron iguales: desenfoque 8/17, tapado 9/16, pixelado 14/16 y ruido 13/15. Las 18 falsas menos fueron de tapado.
- Verificación técnica: la imagen de 1920 × 1080 mantuvo sus dimensiones y la caja obtenida quedó dentro de sus límites. El modo predeterminado produjo los mismos píxeles y regiones que el código anterior en una foto del paquete y en su versión a 1920 px. El servidor local devolvió HTTP 200 para POST /reconocer y GET /reconocida.jpg con el modo experimental y el modelo cargado.
- Reproducción: `python src/experimento_revisor_conjunto.py --app`. Salida cruda en `borradores/e47-bruto.log`. Para usar el modo desde la app, `python src/app_blur.py --revisor-experimental`. Falta medir en escenas nuevas anotadas.

## E48 · 2026-11-29 · Reconocimiento en una muestra externa de Open Images

- Protocolo congelado antes de la evaluación: 90 imágenes de la partición de validación pública de Open Images, escogidas sin reemplazo con semilla 73, de escenas con caja facial humana. Excluir cajas de grupo y exigir cara de al menos 48 px de alto. Asignar 40 desenfoques, 25 tapados y 25 fotos intactas. Las ediciones usan la función de la app y se conservan las cajas exactas para IoU ≥ 0,5. Comparar el revisor original y el experimental por el flujo de la app, con unión y cortes de E46, sin reajustarlos. Guardar imágenes y registros individuales fuera del repositorio. Las ediciones son sintéticas.

- Selección: ordenar por ID, barajar con semilla 73, usar la caja facial de mayor área entre las no agrupadas que cubren al menos el 6 % de la altura y exigir ≥48 px de alto y ≥16 px de ancho tras descargar. Se comprobaron los 90 ID contra `division_openimages.csv` y los dHash contra ambas divisiones versionadas. Cero ID repetidos y cero distancias ≤6 bits (mínima: 8). Los ID y los JPG quedan en el espacio local de trabajo.
- Fuente: [descarga oficial de Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html), [anotaciones de cajas de validación](https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv) y archivos de CVDF. Un segundo sorteo con semilla 73 asignó el tipo, la forma, los parámetros de edición y la calidad JPEG de las fotos editadas.

- Resultado en la app: 90 fotos, con 40 desenfoques (13 óvalos), 25 tapados (9 óvalos) y 25 intactas. Cajas falsas 120 → 83 (1,333 → 0,922 por foto), todas las descartadas tenían etiqueta de tapado (81 → 44). Fotos intactas con alarma 9/25 → 8/25. Desenfoques correctos 30/40 → 30/40, con 9/13 óvalos correctos en ambos casos. Tapados correctos 22/25 → 18/25.
- Conclusión: el descenso de falsas se repite en escenas externas, pero se pierden cuatro tapados correctos y no se reproduce la mejora de desenfoque. La variante sigue siendo opcional y no se ajustaron umbrales con esta muestra. Las ediciones se aplicaron a una cara por foto, con un solo sorteo; quedaron fuera pixelado y ruido como ediciones reales.
- Salida cruda en `borradores/e48-bruto.log`. Las utilidades locales de selección y evaluación son `preparar_open_images_e37.py` y `evaluar_open_images_e37.py` en la carpeta de trabajo de la sesión.

## E51 · 2026-12-06 · Prueba final del detector de la app (siete fuentes) — plan, antes de correr
(E49 y E50 son del punto 5, D23.)
- **Pregunta:** ¿cuánto encuentra el detector de la app en datos que nunca se usaron, por conjunto, y cuánto se aleja de lo medido en validación (recall de la cara principal 0,812 / 0,813 con 0,31 / 0,30 falsos positivos por imagen en WIDER / Open Images, E41)? Es una medición, no una elección: **no se cambia nada después de ver el resultado**, y se reporta tal como salga.
- **Modelo congelado (D22):** `modelos/fusion_lbp_giros30.pkl`, que reúne siete fuentes: dlib, dlib ±30°, Haar frontal, Haar de perfil, HOG+SVM y la cascada LBP propia con cara mínima de 80 px. Umbral 0,1 y máximo 3 caras, como en la app. Para la trazabilidad, los primeros 16 caracteres del SHA-256 de cada archivo usado: `fusion_lbp_giros30.pkl` a83dcf4a54d4e7e1, `cascada_lbp.pkl` a4fecc0ddfdb010d, `hogsvm_cara.npz` 92b44f17fe95d59e, `datos/correccion_cajas.json` 01279a70918dc1c6, y para la línea base `fusion_rapido.pkl` 01e6bea579d65c36. Son los modelos de la máquina de Edgar (reconstruidos en E41).
- **Líneas base, sobre las mismas imágenes:** `fusionrapido_t0.1` (el modelo anterior de la app), `dlib_x0` y `haar_0grados` (el método trivial).
- **Datos:** los cuatro conjuntos reservados, cargados con `src/prueba_final.py` (detalle en `procesamiento-dataset.md`). Conteos de `prueba_final.py contar`, que solo lee las anotaciones y no corre ningún detector:

  | Conjunto | Imágenes | Regla D13 (cara principal) | Regla D1 (al menos una cara) | Caras ≥ 48 px |
  |---|---|---|---|---|
  | `test` de WIDER (`division_wider.csv`) | 1.932 | 800 | 1.931 | 4.600 |
  | `test` de Open Images (`division_openimages.csv`) | 2.494 | 1.607 | 2.494 | 5.936 |
  | `WIDER_val` oficial sin las 19 repetidas (D14) | 3.207 | 1.288 | 3.203 | 7.710 |
  | FDDB (las 2.835 anotadas) | 2.835 | 2.524 | 2.835 | 4.767 |

- **Cómo se cuenta (igual que en validación):** imagen a 800 px de ancho e IoU ≥ 0,5. Con la regla D13 se toman las imágenes de 1 a 3 caras cuya cara mayor mide 96 px o más, y se reportan el recall de la cara principal, el recall de las caras secundarias de 48 px o más (en total, de 48 a 96 px y de 96 px o más), los falsos positivos por imagen, la precisión y los segundos por imagen; las cuentas son las de `evaluar_principal.py`. Con la regla D1 se toman todas las imágenes con al menos una cara, y solo cuentan las caras de 48 px o más (recall, precisión y recall por tamaño); las cuentas son las de `evaluar_caras.py`. Todo se reporta **por conjunto** y las dos reglas no se comparan entre sí.
- **Qué se corre:** la regla D13 con los cuatro detectores; la regla D1 con el de la app, `dlib_x0` y `haar_0grados`. `fusion_rapido` solo entra en D13, por tiempo. Comandos, desde la raíz del repo, con `PROCESOS_EVAL=3` y prioridad baja:
  `python src/prueba_final.py detectar todos <detector> <principal|todas> --confirmo-una-vez`, después `python src/prueba_final.py resumir <detectores>`. Las cajas quedan en `datos/prueba_final/` (fuera de git) y la salida de la consola en `borradores/e51-bruto.log`. Si se corta, se reanuda donde quedó; eso no cuenta como volver a correr.
- **Tiempo estimado (sin medir en la prueba):** el detector de la app tardó entre 1,9 y 4,9 s por imagen y proceso con 3 procesos (ensayo de abajo y E41). Para las 6.219 imágenes de D13 serían entre 1,1 y 2,8 h; para las 10.463 de D1, entre 1,8 y 4,8 h. `fusion_rapido` tarda alrededor de un 35 % menos, y dlib y Haar son mucho más rápidos.
- **Límites conocidos de antemano:** las cajas de FDDB vienen de elipses pasadas a rectángulos, con otra forma que las de WIDER y Open Images, y eso puede bajar el IoU. No se recalcula la corrección de cajas para FDDB, porque eso sería ajustar con la prueba. `WIDER_val` cuenta también las caras marcadas «invalid», igual que `wider-yolo`, que guarda 159.420 de las 159.424 cajas de `WIDER_train`, invalid incluidas. Con unas 800–2.500 imágenes por conjunto, el margen estadístico del recall de la cara principal es de unos ±1–2 puntos.
- **Comprobación del código (2026-12-06, solo con `val`, no es la prueba):** `prueba_final.py ensayo 15 1 dlib_x0,fusionlbpgiros30_t0.1` y `evaluar_principal.py val 15 1` con los mismos dos detectores dan **las mismas cifras** en las 15 + 15 imágenes (por ejemplo, el de la app: recall de la principal 0,867 / 0,733, falsos positivos 0,467 / 0,6, precisión 0,75 / 0,625; solo cambian los segundos). La regla D1 se copió de `evaluar_caras.py`, pero no se comparó con él, porque ese script solo lee `wider-yolo`. Sin `--confirmo-una-vez`, `detectar` se niega a correr.
- **Corrida (2026-12-06, de 16:47 a 20:20, 3 h 33 min; log `borradores/e51-bruto.log`):** una sola vez, en el orden del plan, sin cortes. Ninguna imagen ilegible. No se cambió nada después.
- **Resultado, regla D13 (cara principal).** Tabla generada con `python src/prueba_final.py tabla` a partir de las cajas guardadas: una fila por conjunto y detector, una columna por métrica.

  | Conjunto | Detector | Imágenes | Recall cara principal | Precisión (caras ≥ 48 px) | Recall (caras ≥ 48 px) | F1 (caras ≥ 48 px) | Falsos positivos por imagen |
  |---|---|---:|---:|---:|---:|---:|---:|
  | `test` WIDER | Haar 0° (trivial) | 800 | 0,601 | 0,694 | 0,577 | 0,630 | 0,365 |
  | `test` WIDER | dlib ×0 | 800 | 0,650 | 0,959 | 0,596 | 0,735 | 0,036 |
  | `test` WIDER | Combinado rápido (app anterior) | 800 | 0,796 | 0,795 | 0,764 | 0,780 | 0,282 |
  | `test` WIDER | **App: 7 fuentes** | 800 | 0,823 | 0,789 | 0,792 | 0,791 | 0,304 |
  | `test` Open Images | Haar 0° (trivial) | 1607 | 0,519 | 0,689 | 0,519 | 0,592 | 0,357 |
  | `test` Open Images | dlib ×0 | 1607 | 0,606 | 0,959 | 0,577 | 0,721 | 0,037 |
  | `test` Open Images | Combinado rápido (app anterior) | 1607 | 0,780 | 0,799 | 0,748 | 0,773 | 0,286 |
  | `test` Open Images | **App: 7 fuentes** | 1607 | 0,798 | 0,783 | 0,767 | 0,775 | 0,325 |
  | `WIDER_val` oficial | Haar 0° (trivial) | 1288 | 0,590 | 0,664 | 0,564 | 0,610 | 0,400 |
  | `WIDER_val` oficial | dlib ×0 | 1288 | 0,634 | 0,961 | 0,593 | 0,734 | 0,033 |
  | `WIDER_val` oficial | Combinado rápido (app anterior) | 1288 | 0,795 | 0,769 | 0,765 | 0,767 | 0,322 |
  | `WIDER_val` oficial | **App: 7 fuentes** | 1288 | 0,804 | 0,778 | 0,779 | 0,779 | 0,311 |
  | FDDB | Haar 0° (trivial) | 2524 | 0,865 | 0,872 | 0,791 | 0,830 | 0,165 |
  | FDDB | dlib ×0 | 2524 | 0,848 | 0,891 | 0,767 | 0,825 | 0,134 |
  | FDDB | Combinado rápido (app anterior) | 2524 | 0,959 | 0,887 | 0,902 | 0,895 | 0,163 |
  | FDDB | **App: 7 fuentes** | 2524 | 0,973 | 0,909 | 0,918 | 0,914 | 0,130 |

  Precisión, recall y F1 se calculan sobre todas las caras de 48 px o más de esas imágenes (la principal y las secundarias), con F1 = 2·TP / (2·TP + FP + FN). Si una predicción acierta una cara más chica, no se cuenta ni como acierto ni como error (D1). **El F1 se agregó después de ver los resultados**, a pedido del equipo para el informe. Sale de las mismas cajas, sin volver a correr nada, y no se usó para elegir ni ajustar nada. La precisión de esta tabla coincide con la de `evaluar_principal.py`, salvo en Haar, donde difiere en 0,001 (0,689 frente a 0,690 en Open Images y 0,664 frente a 0,665 en `WIDER_val`), porque esta cuenta no tiene en cuenta los aciertos a caras de menos de 48 px.
  Recall de las caras secundarias de 48 px o más, en el mismo orden de conjuntos: Haar 0,520 / 0,518 / 0,500 / 0,617; dlib ×0 0,471 / 0,522 / 0,492 / 0,576; `fusion_rapido` 0,691 / 0,686 / 0,690 / 0,767; app 0,723 / 0,708 / 0,715 / 0,788.
- **Resultado, regla D1 (todas las imágenes; solo cuentan las caras de 48 px o más).** Misma tabla generada:

  | Conjunto | Detector | Imágenes | Caras ≥ 48 px | Precisión | Recall | F1 | Recall 48–96 px | Recall ≥ 96 px | Falsos positivos por imagen |
  |---|---|---:|---:|---:|---:|---:|---:|---:|---:|
  | `test` WIDER | Haar 0° (trivial) | 1931 | 4600 | 0,766 | 0,499 | 0,604 | 0,456 | 0,568 | 0,363 |
  | `test` WIDER | dlib ×0 | 1931 | 4600 | 0,951 | 0,256 | 0,403 | 0,043 | 0,602 | 0,032 |
  | `test` WIDER | **App: 7 fuentes** | 1931 | 4600 | 0,738 | 0,435 | 0,548 | 0,277 | 0,694 | 0,368 |
  | `test` Open Images | Haar 0° (trivial) | 2494 | 5936 | 0,748 | 0,487 | 0,590 | 0,451 | 0,511 | 0,391 |
  | `test` Open Images | dlib ×0 | 2494 | 5936 | 0,956 | 0,384 | 0,548 | 0,092 | 0,579 | 0,043 |
  | `test` Open Images | **App: 7 fuentes** | 2494 | 5936 | 0,813 | 0,566 | 0,667 | 0,344 | 0,714 | 0,309 |
  | `WIDER_val` oficial | Haar 0° (trivial) | 3203 | 7710 | 0,755 | 0,473 | 0,582 | 0,436 | 0,535 | 0,369 |
  | `WIDER_val` oficial | dlib ×0 | 3203 | 7710 | 0,956 | 0,243 | 0,387 | 0,047 | 0,572 | 0,027 |
  | `WIDER_val` oficial | **App: 7 fuentes** | 3203 | 7710 | 0,741 | 0,442 | 0,554 | 0,296 | 0,688 | 0,372 |
  | FDDB | Haar 0° (trivial) | 2835 | 4767 | 0,876 | 0,739 | 0,802 | 0,487 | 0,800 | 0,176 |
  | FDDB | dlib ×0 | 2835 | 4767 | 0,897 | 0,687 | 0,778 | 0,241 | 0,794 | 0,133 |
  | FDDB | **App: 7 fuentes** | 2835 | 4767 | 0,918 | 0,837 | 0,876 | 0,509 | 0,916 | 0,126 |

  **`fusion_rapido` no tiene cifras D1**: por tiempo, solo se corrió en las imágenes de D13 (así estaba en el plan). `resumir` igual imprime una línea «D1» para él, pero esa línea usa solo esas imágenes y **no vale**: era un error del script, que no limitaba D1 a los detectores corridos con «todas». Ya está corregido: ahora `resumir` muestra «sin cifras» en ese caso, y las demás cifras salen idénticas.
- **Lectura:**
  - **Frente a validación** (E41: 0,812 / 0,813): el recall de la cara principal en datos nuevos es 0,823 (`test` WIDER), 0,798 (`test` Open Images) y 0,804 (`WIDER_val`). Las diferencias son de +1,1, −1,5 y −0,8 puntos, dentro del margen. **No hubo sobreajuste visible a la validación.** Los falsos positivos por imagen también se mantienen (0,30–0,33 frente a 0,30–0,31).
  - **Frente al modelo anterior de la app:** el de 7 fuentes gana en los cuatro conjuntos (+2,7, +1,8, +0,9 y +1,4 puntos), con los falsos positivos casi iguales. La ventaja es más chica que en validación (+2,5 y +2,6). En `WIDER_val` y FDDB queda dentro del margen, así que **en datos nuevos la mejora es pequeña y no es segura en todos los conjuntos**.
  - **Frente a los métodos simples:** en la cara principal gana entre 12 y 19 puntos a dlib ×0 y entre 11 y 28 puntos a Haar (la diferencia más chica es en FDDB). dlib ×0 sigue siendo el más preciso (0,96), pero pierde 1 de cada 3 caras principales.
  - **F1 (agregado después):** con la regla D13, el detector de la app tiene el F1 más alto en los cuatro conjuntos (0,791 / 0,775 / 0,779 / 0,914). Frente al modelo anterior gana +1,1, +0,2, +1,2 y +1,9 puntos: en Open Images es prácticamente un empate, porque la app gana recall pero pierde precisión. dlib ×0 queda en 0,72–0,74 (0,83 en FDDB) y Haar en 0,59–0,63 (0,83 en FDDB). Con la regla D1, en WIDER el F1 más alto es el de Haar (0,604 y 0,582 frente a 0,548 y 0,554), por el tope de 3 caras; en Open Images y FDDB gana la app (0,667 y 0,876).
  - **FDDB (el dataset que quedó fuera):** 0,973 de recall de la cara principal. Son fotos de prensa, con caras más grandes y de frente; los métodos simples también suben (0,85–0,87). La forma distinta de las cajas de FDDB no bajó el recall de la cara principal.
  - **Regla D1:** en WIDER, el detector de la app encuentra menos caras que Haar (0,435 frente a 0,499), porque **se queda con 3 caras como máximo** (D13). Ese tope es la razón de diseño: buscar la cara principal, no todas las caras de una multitud. En Open Images y FDDB, que tienen menos caras por foto, gana a Haar.
  - **Segundos por imagen:** no sirven para comparar velocidades. Corrieron 3 procesos a la vez con prioridad baja, y el último tramo (`fusion_rapido` en FDDB, 5,46 s por imagen frente a 0,64 s del modelo de la app en esas mismas fotos) coincidió con otra carga en el portátil. Las cifras de velocidad válidas siguen siendo las de E41, medidas en un solo hilo.
- **Límites:** una sola corrida; los modelos son los de la máquina de Edgar; los márgenes son de unos ±1–2 puntos por conjunto; en FDDB y `WIDER_val` las cajas no son las mismas que se usaron para entrenar la corrección de cajas.

## E52 · 2026-12-11 · Por qué falla el desenfoque en el revisor, y matriz de confusión
- **Pregunta:** ¿se puede subir la detección de desenfoques (62 reales, solo 24 encontradas en las imágenes 150–300 de val v2) buscando la huella del desenfoque de la app? La app achica la región a ¼ y la agranda con interpolación lineal; eso debería dejar un patrón con período ≈ 4 px en la segunda derivada.
- **Método:** ventanas de hasta 64×64 en el centro de cada región desenfocada frente a ventanas del mismo tamaño en zonas sin editar; se pliega el perfil medio de |segunda derivada| con períodos de 3,95 a 4,5 y se mide qué tan marcado es el pico.
- **Resultado:** no separa. AUC 0,55 contra fondo y 0,59 contra otras zonas editadas. Solo ayuda en regiones pequeñas con JPEG fuerte (mediana 3,2 en ventanas de 40–64 px) y casi nada en regiones grandes: con un desenfoque fuerte la imagen reducida queda tan lisa que el patrón se pierde en el redondeo a 8 bits y en el JPEG. No se integró.
- **Diagnóstico (combinado E22, umbral 0,95, imágenes 150–300):** los desenfoques encontrados dependen sobre todo del tamaño de la región: lado menor < 60 px, 1 de 19; 60–100 px, 5 de 23; 100–150 px, 6 de 7; ≥ 150 px, 12 de 13. También bajan con JPEG de menor calidad (q < 80: 4 de 22; q ≥ 90: 13 de 20) y con óvalo (27 %) frente a rectángulo (47 %).
- **Matrices de confusión** (`src/matriz_confusion_revisor.py`, solo números): imágenes 150–300 reproducen E29 (158 de 242 localizadas, 106 falsas, tipo 152/158). Imágenes 150–600: todas las zonas, 452 de 675 localizadas (67 %), 326 falsas; solo zonas con lado menor ≥ 100 px, 191 de 222 (86 %), tipo correcto 185/191, desenfoque 42 de 58 (72 %, frente a 42 % con todas las zonas), 326 falsas (199 como tapado).
- **Conclusión:** el desenfoque falla sobre todo en caras chicas, que la app nunca esconde (solo la cara principal, de 96 px o más); en ≈ 100 px o más se encuentra el 72 %. Lo que sigue mal son las falsas alarmas de tapado. Para mejorar el desenfoque habría que reentrenar el bosque con parches más chicos o varias escalas (no hecho). Los números de 100 px o más se escogieron por el diseño de la app, no mirando el resultado, y se muestran junto a la matriz de todas las zonas.

## E53 · 2026-12-11 · Gráficas de entrenamiento y de validación de los modelos clásicos — plan, antes de correr
- **Pregunta:** ¿cómo se comportaron los modelos durante el entrenamiento (sobreajuste, parada, avance por etapa o ronda) y cómo cambia la métrica de la cara principal en `val` al mover el umbral del segundo paso? Es una pregunta descriptiva: no se elige ni se ajusta nada con estas gráficas.
- **Qué se grafica y de dónde sale (nada se reentrena):**
  0. **Modelos:** los congelados en la prueba final (E51); comprobado el 2026-12-11 con los mismos primeros 16 caracteres del SHA-256: `fusion_lbp_giros30.pkl` a83dcf4a54d4e7e1, `cascada_lbp.pkl` a4fecc0ddfdb010d (18 etapas), `hogsvm_cara.npz` 92b44f17fe95d59e, `datos/correccion_cajas.json` 01279a70918dc1c6, `fusion_rapido.pkl` 01e6bea579d65c36. No es el modelo de 20 etapas entrenado en otro equipo el 2026-12-11 (bitácora 13:10).
  1. **Detector combinado** (`modelos/fusion_rapido.pkl` y `modelos/fusion_lbp_giros30.pkl`): pérdida logarítmica por árbol en entrenamiento y en la «validación interna» que guarda el propio `HistGradientBoostingClassifier` (`train_score_`, `validation_score_`). Esa validación interna es el 15 % de los grupos de entrenamiento que el boosting aparta para la parada temprana (`validation_fraction=0.15`, `random_state=1`, para 20 árboles sin mejora): **no es la división `val` del proyecto**. Si hay más de 10.000 grupos, sklearn calcula la pérdida de entrenamiento sobre una submuestra de 10.000.
  2. **Cascada LBP** (`borradores/e41-cascada.log`): por etapa, número de clasificadores débiles, acierto y falsas de la etapa sobre sus propios datos de entrenamiento, y tasa de falsas acumulada **medida al minar** negativos (ventanas sin cara de las 4.500 imágenes de entrenamiento que pasan todas las etapas anteriores).
  3. **HOG+SVM propio** (`borradores/e41-base.log`, el modelo de esta máquina): exactitud de entrenamiento y número de negativos en cada ronda de negativos difíciles. El SVM lineal no tiene curva por iteraciones.
  4. **Curva de umbral en `val`**: recall de la cara principal frente a falsos positivos por imagen, umbral de 0,02 a 0,95, por dataset (804 WIDER + 1.549 Open Images), para los dos modelos combinados, con las candidatas ya guardadas en `datos/cache_fusion_e31_lbp80.pkl` (parte `validacion`) y el mismo conteo que `ablacion_fusion.py medir` (IoU ≥ 0,5, tope de 3 cajas, no cuenta como falso positivo lo que cae sobre una cara < 48 × 0,8 px). Se marcan los umbrales 0,1 (app) y 0,2.
- **Comprobación:** a umbral 0,1 la curva debe dar lo mismo que E41 sobre este caché (`fusion_lbp_giros30` ≈ 0,817 / 0,811; base reentrenada ≈ 0,786 / 0,789). Si no coincide, se reporta y no se usan las curvas.
- **Fuera:** `test`, `WIDER_val` y FDDB no se tocan. El revisor (bosque aleatorio) queda fuera: no tiene curva por iteraciones y una curva de aprendizaje obliga a reentrenar.
- **Script:** `src/graficas_entrenamiento.py` (con `.venv`, scikit-learn 1.9.1, la versión con la que se guardaron los modelos; necesita `matplotlib`). Figuras en `borradores/figuras/e53-*.png` (solo curvas, ninguna foto); cifras en `borradores/e53-bruto.log`.
- **Resultado (2026-12-11, máquina de Edgar, Windows, `.venv` con Python 3.12, scikit-learn 1.9.1, matplotlib 3.11.2; salida cruda `borradores/e53-bruto.log`; figuras `borradores/figuras/e53-*.png`).**
  - **Comprobación superada:** a umbral 0,1 la curva da `fusion_rapido` 0,786 / 0,32 (WIDER) y 0,789 / 0,29 (Open Images), igual que la «base reentrenada» de E41; `fusion_lbp_giros30` 0,817 / 0,31 y 0,811 / 0,31, frente a 0,817 / 0,32 y 0,811 / 0,31 en E41. La diferencia de 0,01 en falsos positivos viene de que aquí se usa la tabla de corrección de cajas guardada con el modelo (como la app) y E41 usó `datos/correccion_cajas.json`.
  - **Pérdida del segundo paso** (`e53-perdida-fusion.png`): `fusion_rapido` 0,275 → 0,0165 en entrenamiento y 0,0473 en la validación interna (mínimo 0,0470 en el árbol 145 de 165); `fusion_lbp_giros30` 0,214 → 0,0142 y 0,0470 (mínimo 0,0469 en el árbol 137 de 157). Las curvas van juntas hasta unos 25 árboles; después la de entrenamiento sigue bajando y la interna se aplana, y la parada temprana corta 20 árboles después del mínimo. La brecha final (≈ 0,03) muestra que el modelo se ajusta más a sus datos que a los que no ve, pero la pérdida interna no sube: no hay sobreajuste que empeore la validación interna. Ojo: la pérdida es baja en valor absoluto porque la mayoría de los grupos son negativos.
  - **Cascada** (`e53-cascada-etapas.png`): 18 etapas, de 13 a 35 débiles (516 en total; las etapas tardías necesitan más para separar negativos cada vez más difíciles). Acierto 0,9950–0,9951 y falsas 0,464–0,500 en todas, como pedía la meta. Falsas acumuladas medidas al minar: 0,443 tras 1 etapa y 2,69e-05 tras 18; el producto de las falsas por etapa (2,4e-06) es unas 10 veces más optimista, porque cada etapa se mide sobre sus propios negativos. Acierto acumulado esperado 0,915 (producto), medido sobre datos de entrenamiento.
  - **HOG+SVM** (`e53-hogsvm-rondas.png`): exactitud de entrenamiento 0,950 → 0,938 → 0,933 al pasar de 23.999 a 53.943 y 54.318 negativos. Baja porque se agregan justo los negativos que el SVM confundía; la segunda ronda casi no encuentra nuevos (375), señal de que ya no había mucho más que minar.
  - **Curva de umbral en `val`** (`e53-umbral-val.png`): `fusion_lbp_giros30` queda por encima de `fusion_rapido` en todo el rango y en los dos datasets (unos 2–3 puntos de recall con los mismos falsos positivos). De 0,1 a 0,2 se pierden unos 2 puntos de recall y se ahorra casi la mitad de los falsos positivos (0,31 → 0,18). Por debajo de 0,1 el recall sube poco (máximo 0,841 / 0,831 con 0,96 / 0,91 falsos positivos a 0,02). Recall de la cara principal en la curva a 0,02: 0,813 / 0,807 (rápido) y 0,841 / 0,831 (LBP + giros).
  - **Límites:** las cifras de la curva son de una sola división y un solo entrenamiento; margen ≈ ±1,5 puntos. La pérdida y la cascada se miden sobre datos de entrenamiento (la «validación interna» también sale de entrenamiento). Ningún umbral ni modelo se cambió por este experimento; `test`, `WIDER_val` y FDDB siguen sin tocar.
- **Reproducir:** `python src/graficas_entrenamiento.py` (unos 40 s la curva de `val` con 3 procesos; con `--sin-umbral`, segundos). Necesita `matplotlib` (`pip install -r requirements-graficas.txt`), los modelos de `modelos/`, los logs de E41 y, para la curva, `datos/cache_fusion_e31_lbp80.pkl` y las imágenes de `entradas/`.
