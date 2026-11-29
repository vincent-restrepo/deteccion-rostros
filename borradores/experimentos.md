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

## E31 · 2026-11-29 · Candidatas y verificación de desenfoque

- Pregunta: ¿sumar las cajas de desenfoque de las reglas y verificar la caída de nitidez en el contorno recupera zonas con menos falsas alarmas?
- Método: comparar el combinado E29, el combinado con verificación de desenfoque y el combinado con verificación más candidatas de reglas. La verificación compara la energía del Laplaciano en bandas dentro y fuera de la caja, exige respaldo en varios lados y usa dos escalas de suavizado.
- Datos: v2 de cuatro tipos, validación generada con semilla 2. Calibración en las primeras 150 imágenes y comprobación en las siguientes 150, con el umbral congelado. No se usa test.
- Métricas: localización a IoU ≥ 0,5, aciertos de ubicación y tipo por clase, falsas por imagen y fotos naturales con alarma. Se informa por separado si cada desenfoque carece de caja con IoU suficiente o tiene una caja con otro tipo.
- Resultado (Windows, OpenCV 4.10.0, scikit-learn 1.9.1 y predicción en un hilo): se reprodujo E29 en las 150 imágenes de comprobación, con 158/242 zonas localizadas, 106 falsas, precisión 0,598, tipo correcto 0,962 y alarma en 7/45 fotos sin edición. De los 62 desenfoques, 24 tuvieron caja con IoU ≥ 0,5 y 21 también tuvieron el tipo correcto.
- Verificación sola, umbral 0 elegido en calibración: en comprobación, desenfoques localizados 23/62, tipo correcto 20/62, cajas falsas 101 (0,673 por imagen, frente a 0,707), de las cuales 11 fueron etiquetadas como desenfoque (antes 16). Hubo alarma en las mismas 7/45 fotos sin editar.
- Verificación más rescate: ningún umbral pasó el criterio en calibración. Las fotos sin edición con alarma fueron 10–12 según el umbral, frente a 9 en la base. No se probó esta variante en la partición de comprobación.
- Diagnóstico y decisión de integración: de los 41 desenfoques sin acierto completo en la base, 38 quedaron sin caja emparejada y 3 tuvieron otro tipo. Entre óvalos, 7/26 tuvieron ubicación y tipo correctos, frente a 14/36 en rectángulos. Tapado concentró 71 de las 106 cajas falsas. El filtro solo intercambia un desenfoque correcto por cinco falsas menos y el rescate no pasó calibración. Las variantes quedan como experimento. El siguiente ensayo debe medir la cobertura de candidatas ovaladas y estudiar por separado las falsas cajas de tapado.
- Límites: el paquete contiene 600 imágenes y los orígenes registrados apuntan a WIDER. E31 usa 300 imágenes de una sola semilla. Sin prueba con otra semilla ni evaluación final. Salida cruda: `borradores/e31-bruto.log`.

### Ejecutar E31 en PowerShell

Con las imágenes de validación v2 y el modelo local de cuatro tipos indicados en [la guía de reproducción](guia-reproducir.md), correr desde la raíz:

```powershell
python src/experimento_desenfoque.py
```

El informe JSON muestra los resultados del revisor combinado original y de las dos variantes. En cada variante se elige el umbral que más desenfoques localiza y etiqueta correctamente en las primeras 150 imágenes, sujeto a que no suban ni las cajas falsas ni las fotos limpias con alarma. El desempate favorece menos cajas falsas. Si ninguna configuración pasa, el umbral queda en `null`. En las siguientes 150 imágenes se aplica el umbral elegido una sola vez. Evaluar el resultado por clase y por forma antes de integrar un cambio en la app.

## E32 · 2026-11-29 · Diagnóstico exploratorio de falsas cajas de tapado

- Datos: primeras 150 imágenes de validación v2 del paquete verificado en E31. Las 300 últimas quedan reservadas.
- Método: registrar cada caja del combinado, distinguir si provino de las reglas o del bosque y emparejar a IoU ≥ 0,5. Para las cajas de tapado se midió la segunda mayor diferencia absoluta de medianas en bandas de 6 px, interior y exterior, en el tramo central de los cuatro lados.
- Base: 35 tapados bien localizados y etiquetados; 147 falsas en total, 94 como tapado. De esas 94, 77 fueron del bosque (66 sin solape sustancial y 11 con solape parcial con un tapado real); 17 salieron de las reglas (13 sin solape sustancial y 4 con solape parcial con un pixelado real). Solape sustancial significa IoU ≥ 0,1 para este diagnóstico.
- Resultado exploratorio: exigir al menos 5 niveles de gris en el segundo lado con mayor contraste en todas las cajas de tapado redujo las falsas de tapado de 94 a 17 y las alarmas en fotos limpias de 9 a 4, pero perdió 14 de 35 aciertos de tapado. Incluso un corte de 1 nivel perdió 11 aciertos. Aplicar un corte de 10 solo a cajas de las reglas conservó los 35 aciertos y quitó una falsa. Son resultados sobre las fotos usadas para explorar los umbrales.
- Conclusión: priorizar las cajas de tapado del bosque, pero considerar una señal que también acepte tapados reales cuyo contraste no acompaña a los lados de la caja, como puede ocurrir con óvalos. El filtro directo queda descartado por la pérdida de aciertos. No se integraron cambios ni se usó la reserva.

## E33 · 2026-11-29 · Contraste en contorno ovalado para tapado

- Pregunta: ¿comparar bandas a ambos lados de un contorno elíptico permite rechazar falsas cajas de tapado del bosque conservando los aciertos?
- Protocolo: comparar el contraste rectangular de E32 con un contraste elíptico a distintas escalas de la caja, tomando el mejor respaldo de ambos. Calibrar sobre las primeras 150 fotos. Solo se evalúa en las últimas 300 si, en calibración, conserva los aciertos de tapado y reduce falsas sin aumentar las fotos sin edición con alarma.

- Extensión exploratoria tras el barrido inicial: si el contorno carece de contraste, se permite que una confianza alta del clasificador de tipo respalde la caja. Se calibra este segundo umbral en las mismas 150 fotos y se mantiene el criterio de paso a la reserva.

- Calibración: con contorno solo, el umbral más bajo (0,01) perdió un tapado correcto. Con el respaldo de confianza, se eligieron contorno ≥ 0,01 o confianza de tipo ≥ 0,95. Se conservaron 35 tapados correctos y bajaron las falsas de 147 a 82 y las fotos limpias con alarma de 9 a 6.
- Comprobación: últimas 300 fotos (301–600), con el criterio congelado. Falsas totales 220 → 159 (0,733 → 0,530 por foto), falsas de tapado 128 → 67, fotos limpias con alarma 23/116 → 13/116. Tapados bien localizados y etiquetados 74/112 → 73/112. Desenfoque 46/109, pixelado 83/102 y ruido 86/110 en ambas variantes.
- Conclusión: el cambio reduce falsas alarmas con un costo de un tapado correcto en la reserva. Queda como candidato de evaluación. La app tiene un paso de unión y puede reescalar fotos grandes, por lo que las cifras corresponden al combinado evaluado y falta confirmar el efecto en el flujo de la app y con otra semilla.
- Reproducción: desde la raíz, `python src/experimento_tapado.py` con los datos y modelo de E31. Salida cruda en `borradores/e33-bruto.log`.

### Diagnóstico de candidatas de desenfoque en calibración

Con las mismas 150 fotos y buscando la mejor coincidencia por etiqueta real (sin emparejamiento exclusivo), 14 de 22 desenfoques ovalados quedaron sin ninguna caja con IoU ≥ 0,1. Otros dos solo tuvieron coincidencia parcial (0,1 ≤ IoU < 0,5) y seis tuvieron caja de desenfoque con IoU ≥ 0,5. En rectángulos, de 39 casos hubo 15 sin solape sustancial, nueve parciales, cinco con caja de otro tipo a IoU ≥ 0,5 y diez con caja de desenfoque a IoU ≥ 0,5. En esta muestra, el problema dominante en óvalos fue que el combinado no propuso una caja cercana.

## E34 · 2026-11-29 · Candidatas multiescala para desenfoque

- Pregunta: ¿se recuperan desenfoques ovalados usando componentes de baja nitidez a varias escalas, sin exigir el relleno rectangular de las reglas actuales?
- Exploración: mapear la caída local de energía del Laplaciano, agrupar las zonas de baja nitidez, medir consistencia del contraste centro-contorno y añadir cajas sin duplicar las del revisor. Usar las primeras 150 fotos del paquete y el combinado como referencia. Solo pasar a otra partición si aumentan los desenfoques correctos sin aumentar las falsas ni las fotos limpias con alarma.

- Extensión exploratoria en calibración: verificar las candidatas con el bosque de tipo ya entrenado, usando como segundo corte su probabilidad de desenfoque. El resto de detecciones conserva su orden y prioridad.

- Tras calibración se congela respaldo ≥ 4 y probabilidad de desenfoque ≥ 0,8. Entre los cortes empatados se eligió el primer par del barrido. Comparar los cambios en las últimas 300 fotos, previamente utilizadas en E33 para tapado, con predicción pareada solo donde pueda aparecer una candidata nueva. Fuera de esas fotos el cambio es cero por construcción. Esta comprobación es sobre la misma semilla.

- Resultado de calibración: las propuestas geométricas cubrieron 9 de 16 óvalos sin caja a IoU ≥ 0,5 y 10 de 24 rectángulos sin caja. La cobertura ignora filtros y duplicados. En el barrido geométrico el corte 5 sumó un acierto y una falsa. Con el clasificador y el par congelado se pasó de 16 a 17 desenfoques correctos, con 147 falsas y nueve fotos limpias con alarma en ambos casos.
- Resultado en las 300 fotos de comprobación: seis cambiaron. Cuatro candidatas nuevas acertaron (todas ovaladas) y dos fueron falsas, sin alarmas nuevas en fotos limpias. Sumado a la base de E33, equivale a 46 → 50 de 109 desenfoques bien ubicados y etiquetados y 220 → 222 falsas totales. La variante de tapado E33 se midió por separado, por lo que no se suman sus resultados para inferir una métrica conjunta.
- Conclusión: se recuperaron óvalos, con un costo de dos falsas cajas. El cambio queda experimental y requiere otra semilla antes de considerarlo confirmado.
- Reproducción: `python src/experimento_candidatas_desenfoque.py` y `python src/experimento_candidatas_desenfoque.py --comprobar`. Datos y modelo de E31. Salida cruda en `borradores/e34-bruto.log`.

## E35 · 2026-11-29 · Revisor con las dos variantes

- Pregunta: ¿aplicar el filtro de tapado de E33 y añadir las candidatas de E34 recupera desenfoques y reduce las falsas alarmas en la misma corrida?
- Protocolo: combinado base a 0,95 frente a la variante conjunta en las imágenes 301–600. Primero se verifica el tapado del bosque con contorno ≥ 0,01 o confianza ≥ 0,95; luego se añaden cajas de desenfoque con respaldo ≥ 4, probabilidad ≥ 0,8 e IoU < 0,3 con las cajas aceptadas. Ambos cortes se congelaron en sus experimentos. La muestra ya se usó en E33 y E34, por lo que falta otra semilla para confirmar generalización.

- Prueba complementaria de semilla 37: reutilizar únicamente las fotos sin ediciones de las últimas 300 que tengan una caja facial anotada. Barajar sin reemplazo; aplicar un desenfoque a las primeras 35 y un tapado a las siguientes 35, con forma, intensidad y margen sorteados. Conservar el resto limpias. Usar las ediciones de la app, codificar las editadas en JPEG y evaluar los mismos cortes. Esto prueba otras alteraciones sobre escenas conocidas y no sustituye una validación con escenas nuevas.

- Resultado con semilla 37: 116 imágenes (35 con desenfoque, 35 con tapado y 46 intactas). Falsas totales 82 → 45 (0,707 → 0,388 por imagen), falsas de tapado 56 → 19, fotos limpias con alarma 9/46 → 5/46. Desenfoques correctos 16/35 en ambas variantes; tapados correctos 23/35 → 22/35. Esta prueba respalda la reducción de falsas y no reproduce una ganancia de desenfoque.

- Resultado en las 300 fotos: desenfoques bien localizados y etiquetados 46/109 → 50/109; los aciertos nuevos fueron cuatro ovalados (19/46 → 23/46). Cajas falsas totales 220 → 161 (0,733 → 0,537 por foto); falsas de tapado 128 → 67, falsas de desenfoque 32 → 34. Fotos limpias con alarma 23/116 → 13/116. Tapados correctos 74/112 → 73/112. Pixelado (83/102) y ruido (86/110) conservaron sus aciertos.
- Interpretación: la variante conjunta logró ambos objetivos en las 300 fotos. La reducción de cajas falsas volvió a aparecer con ediciones nuevas de semilla 37, pero en esa prueba la recuperación de desenfoques fue nula. Queda pendiente validar con escenas nuevas y por el flujo de la app, que puede reescalar y unir cajas.
- Reproducción desde la raíz: `python src/experimento_revisor_conjunto.py` y `python src/experimento_revisor_conjunto.py --segunda-semilla`. Salida cruda en `borradores/e35-bruto.log`.

## E36 · 2026-11-29 · Variante experimental en Reconocer transformación

- Protocolo: habilitar E35 mediante `--revisor-experimental` y comparar el flujo de reconocimiento con unión de cajas en 60 fotos (una de cada cinco desde la 301), con cortes de E35 congelados. Además ejecutar una prueba técnica a 1920 px para comprobar que las cajas vuelven a las coordenadas originales. Esta muestra reutiliza escenas de E35.

- Resultados: cajas falsas 44 → 26 (0,733 → 0,433 por foto) y fotos limpias con alarma 1/23 → 0/23. Los aciertos por tipo fueron iguales: desenfoque 8/17, tapado 9/16, pixelado 14/16 y ruido 13/15. Las 18 falsas menos fueron de tapado.
- Verificación técnica: la imagen de 1920 × 1080 mantuvo sus dimensiones y la caja obtenida quedó dentro de sus límites. El modo predeterminado produjo los mismos píxeles y regiones que el código anterior en una foto del paquete y en su versión a 1920 px. El servidor local devolvió HTTP 200 para POST /reconocer y GET /reconocida.jpg con el modo experimental y el modelo cargado.
- Reproducción: `python src/experimento_revisor_conjunto.py --app`. Salida cruda en `borradores/e36-bruto.log`. Para usar el modo desde la app, `python src/app_blur.py --revisor-experimental`. Falta medir en escenas nuevas anotadas.

## E37 · 2026-11-29 · Reconocimiento en una muestra externa de Open Images

- Protocolo congelado antes de la evaluación: 90 imágenes de la partición de validación pública de Open Images, escogidas sin reemplazo con semilla 73, de escenas con caja facial humana. Excluir cajas de grupo y exigir cara de al menos 48 px de alto. Asignar 40 desenfoques, 25 tapados y 25 fotos intactas. Las ediciones usan la función de la app y se conservan las cajas exactas para IoU ≥ 0,5. Comparar el revisor original y el experimental por el flujo de la app, con unión y cortes de E35, sin reajustarlos. Guardar imágenes y registros individuales fuera del repositorio. Las ediciones son sintéticas.

- Selección: ordenar por ID, barajar con semilla 73, usar la caja facial de mayor área entre las no agrupadas que cubren al menos el 6 % de la altura y exigir ≥48 px de alto y ≥16 px de ancho tras descargar. Se comprobaron los 90 ID contra `division_openimages.csv` y los dHash contra ambas divisiones versionadas. Cero ID repetidos y cero distancias ≤6 bits (mínima: 8). Los ID y los JPG quedan en el espacio local de trabajo.
- Fuente: [descarga oficial de Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html), [anotaciones de cajas de validación](https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv) y archivos de CVDF. Un segundo sorteo con semilla 73 asignó el tipo, la forma, los parámetros de edición y la calidad JPEG de las fotos editadas.

- Resultado en la app: 90 fotos, con 40 desenfoques (13 óvalos), 25 tapados (9 óvalos) y 25 intactas. Cajas falsas 120 → 83 (1,333 → 0,922 por foto), todas las descartadas tenían etiqueta de tapado (81 → 44). Fotos intactas con alarma 9/25 → 8/25. Desenfoques correctos 30/40 → 30/40, con 9/13 óvalos correctos en ambos casos. Tapados correctos 22/25 → 18/25.
- Conclusión: el descenso de falsas se repite en escenas externas, pero se pierden cuatro tapados correctos y no se reproduce la mejora de desenfoque. La variante sigue siendo opcional y no se ajustaron umbrales con esta muestra. Las ediciones se aplicaron a una cara por foto, con un solo sorteo; quedaron fuera pixelado y ruido como ediciones reales.
- Salida cruda en `borradores/e37-bruto.log`. Las utilidades locales de selección y evaluación son `preparar_open_images_e37.py` y `evaluar_open_images_e37.py` en la carpeta de trabajo de la sesión.
