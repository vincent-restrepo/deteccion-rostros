# Cosas que deben ir en la presentación final

Lista viva: se agrega un punto cada vez que a Vincent se le ocurre algo.

1. **Qué queríamos hacer.** Decir que quisimos un proyecto con ciertas características (por definir) y que una de ellas fue **no usar métodos preentrenados**: todo se entrena o se arma con visión clásica sobre nuestros propios datos.
   - Apoyo en el repo: regla del curso (solo visión clásica, sin redes neuronales) en `README.md` y `AGENTS.md`.
   - Por definir: las demás características del proyecto.
   - Decisión de Vincent (2026-11-28): lo importante era no usar YOLO ni redes neuronales. El HOG de dlib viene preentrenado, pero es visión clásica (HOG + SVM); se dice abiertamente en la presentación, con su porqué (punto 2). Sigue pendiente confirmarlo con el profesor.

2. **Cada método que usamos, con su porqué.** Para cada uno, la diapositiva dice: qué problema resuelve, por qué este y no otro, y qué evidencia medida lo respalda. Sin cifras inventadas: las de abajo salen de `borradores/experimentos.md`.

   | Método | Para qué lo usamos | Por qué este | Evidencia |
   |---|---|---|---|
   | Haar (cascadas) | Candidatas de cara, frontal y de perfil | Clásico, rápido, aporta perfiles que dlib no ve | Quitar el perfil baja la cara principal de 0,784 a 0,746 (E15) |
   | HOG + SVM propio (entrenado por nosotros) | Fuente de candidatas y verificador | Es lo más cercano a «entrenar nuestro propio detector» sin redes | Solo es peor que dlib, pero suma como fuente del combinado (E13) |
   | dlib HOG (preentrenado) | Fuente de candidatas | Es la fuente más fuerte; **por confirmar con el profesor** | 0,629 de la cara principal solo, con 0,05 s (E12) |
   | Fusión con HistGradientBoosting | Decidir qué cajas son cara | Ninguna fuente sola alcanza; el boosting aprende cuándo creerle a cada una | De 0,698 (mejor fuente sola) a 0,784 con la fusión rápida (E15–E18) |
   | Reglas de píxeles (Laplaciano, bloques, planos) | Revisor: pixelado y tapado | Se puede explicar a mano; no necesita datos | Tipo correcto 0,89 (E10b) |
   | RandomForest sobre rasgos de parche | Revisor: desenfoque y ruido | Las reglas no alcanzan para estos; el bosque aprende combinaciones de rasgos | Tipo correcto 0,95 (E21) |
   | Combinado reglas + bosque | Revisor final | Cada uno gana en lo suyo | Recall 0,568, precisión 0,631, tipo 0,968 (E22) |
   | Landmarks (Facial Keypoints, regresor clásico) | Puntos de la cara, en curso | Solo hay piso medido; falta el método | Piso NME 0,148 (E23) |

   - A completar: por cada fila, la alternativa que descartamos (por ejemplo, redes neuronales: prohibidas por el curso).
   - El porqué de los datos (división sin fuga por dHash, semilla, piso, un solo uso del `test`) va aparte; es lo que más mira el profesor.

3. **Estructura propuesta de la presentación** (pedido de Vincent, 2026-11-28; sus tres prioridades: fórmulas, diagrama de proceso, datasets; decidió que se parte del dataset). Fórmulas tomadas de `src/ediciones.py`.
   1. Qué quisimos hacer y qué no (sin YOLO ni redes; dlib se dice abiertamente) — puntos 1 y 2, en una sola diapositiva.
   2. **Los datos (se parte de aquí).** Qué datasets son y para qué sirve cada uno (WIDER y Open Images para la cara principal; FDDB como prueba externa; Facial Keypoints para landmarks; mksaad solo como comprobación). Cuántas imágenes hay y cómo se dividieron (train/val/test, dHash para que la misma foto no caiga a ambos lados, semilla 20261114). SHA-256 por dataset para que cualquiera reproduzca lo mismo. Regla de «una sola vez» para `test` y FDDB. Cada decisión de datos trae su porqué.
   3. **De los datos salen las transformaciones.** Con las caras de los datasets se generan las imágenes alteradas del revisor (4 tipos en la app, 40 % óvalos, etiqueta de parche con la elipse real). Aquí van las fórmulas, una fila por tipo (de `src/ediciones.py`):
      - Pixelado: bloques b×b (b = 16), cada uno con el promedio de sus píxeles: `P(bloque) = media(píxeles del bloque)`.
      - Desenfoque: región reducida a 1/4, Gauss dos veces con núcleo `k = máx(3, ⌊ancho·fuerza/8⌋ impar)`, vuelta al tamaño original.
      - Tapado: todos los píxeles de la región valen un color fijo (negro, blanco, promedio de la región o aleatorio).
      - Ruido: `salida = (1 − a)·imagen + a·ruido`, con `a = ruido/100` y ruido uniforme en 0–255. Con `a = 1` no queda nada de la cara.
      - Región: caja de la cara agrandada por un margen (`x ± w·margen`), en rectángulo o en óvalo (elipse inscrita).
   4. **Qué hace con ellos cada parte** (diagrama de proceso, dos carriles que no se comunican):
      - Parte A: cámara → fotograma (ancho 640) → candidatas (dlib HOG + Haar + HOG+SVM propio) → fusión HistGradientBoosting (umbral 0,1) → tope 3 cajas → cara principal → edición (fórmulas del bloque 3) → video MJPEG → captura guardada. Se entrena con `train`, se ajusta con `val`.
      - Parte B: solo el archivo guardado → parches 32×32 → reglas de píxeles y bosque → unir zonas vecinas → contorno rojo + tipo. Se entrena con las alteradas generadas.
      - Mensaje clave: B solo recibe el JPG; no sabe dónde editó A (comprobado con un proceso aparte, E24).
   5. Resultados, con intervalo de error (±1,5 puntos) y límites honestos (recall del revisor ≈0,5; cámara real sin probar).
   6. Demo en vivo: captura → «Reconocer transformación».
   7. Trabajo futuro: landmarks M2–M6.

4. **Tratamiento de los datasets y «¿por qué cinco?»** (pedido de Vincent, 2026-11-28; le van a preguntar). Ya están en la presentación como diapositivas «Por qué cinco datasets» y «Cómo tratamos los datos».
   - Respuesta corta: dos para entrenar (WIDER y Open Images), dos para probar sin trampa (WIDER oficial `val` y FDDB) y uno para los puntos de la cara (Facial Keypoints).
   - Honestidad: son cinco descargas pero cuatro fuentes; `wider-yolo` es el `WIDER_train` oficial (D14), no se puede «sumar» al oficial.
   - Se modificó: nada de los píxeles originales; las alteraciones van en copias. Se unificó el formato de las cajas (FDDB trae x1 y1 x2 y2). Se filtró al conjunto de la cara principal (1–3 caras, la mayor ≥ 96 px; el umbral de 96 px sigue sin confirmar).
   - Se juntó: WIDER + Open Images en un solo conjunto (11.334 de entrenamiento = 3.809 + 7.525), agrupando casi repetidas con dHash antes de dividir. FDDB, WIDER oficial y Keypoints quedan aparte.
   - Se excluyó: 19 imágenes del WIDER oficial y 74 de Open Images (casi idénticas a las de prueba); 34 de Open Images heredan la división de WIDER.
