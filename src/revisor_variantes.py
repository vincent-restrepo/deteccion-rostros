"""Señales y candidatas de píxeles de los experimentos E33–E35."""
import cv2
import numpy as np

import revisor


def candidatas(img):
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gris, cv2.CV_32F)
    nitidez = np.log1p(cv2.blur(lap * lap, (15, 15)))
    alto, ancho = gris.shape
    resultados = []
    for escala in (16, 28, 42):
        entorno = cv2.GaussianBlur(nitidez, (0, 0), escala)
        caida = entorno - nitidez
        mascara = (caida >= 1.0).astype(np.uint8)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mascara)
        for componente in stats[1:]:
            x, y, w, h, area = map(int, componente)
            if min(w, h) < 40 or max(w, h) > 7 * escala:
                continue
            if not 0.5 <= w / h <= 1.6 or area < 0.42 * w * h:
                continue
            if x < 5 or y < 5 or x + w + 5 > ancho or y + h + 5 > alto:
                continue
            angulos = np.arange(48, dtype=np.float32) * (2 * np.pi / 48)
            dx, dy = w / 2 * np.cos(angulos), h / 2 * np.sin(angulos)
            cx, cy = x + w / 2, y + h / 2
            interior = cv2.remap(nitidez, (cx + 0.7 * dx)[None, :], (cy + 0.7 * dy)[None, :],
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0]
            exterior = cv2.remap(nitidez, (cx + 1.15 * dx)[None, :], (cy + 1.15 * dy)[None, :],
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0]
            resultado = {"region": list(map(int, (x, y, x + w, y + h))),
                         "tipo": "desenfoque", "respaldo": float(np.percentile(exterior - interior, 35))}
            resultados.append(resultado)
    return sorted(resultados, key=lambda r: -r["respaldo"])


def combinar(base, extras, umbral, confianza=None):
    predicciones = list(base)
    for candidata in extras:
        if candidata["respaldo"] < umbral:
            break
        if confianza is not None and candidata.get("confianza_desenfoque", 0) < confianza:
            continue
        if all(revisor.iou(candidata["region"], p["region"]) < 0.3 for p in predicciones):
            predicciones.append(candidata)
    return predicciones


def respaldo_ovalado(img, caja):
    x0, y0, x1, y1 = caja
    alto, ancho = img.shape[:2]
    rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
    cx, cy = x0 + rx, y0 + ry
    angulos = np.arange(64, dtype=np.float32) * (2 * np.pi / 64)
    dx, dy = rx * np.cos(angulos), ry * np.sin(angulos)
    mejor = 0.0
    for escala in (0.7, 0.85, 1.0, 1.15, 1.3):
        delta = max(0.08, min(0.25, 5 / min(rx, ry)))
        xi, yi = cx + (escala - delta) * dx, cy + (escala - delta) * dy
        xe, ye = cx + (escala + delta) * dx, cy + (escala + delta) * dy
        visible = (xe >= 0) & (xe <= ancho - 1) & (ye >= 0) & (ye <= alto - 1)
        if np.count_nonzero(visible) < 32:
            continue
        interior = cv2.remap(img, xi[None, :], yi[None, :], cv2.INTER_LINEAR)
        exterior = cv2.remap(img, xe[None, :], ye[None, :], cv2.INTER_LINEAR)
        diferencias = np.abs(exterior[0, visible] - interior[0, visible]).mean(axis=1)
        mejor = max(mejor, float(np.percentile(diferencias, 25)))
    return mejor


def puntuar(img, predicciones):
    color = img.astype(np.float32)
    for p in predicciones:
        if p["tipo"] != "tapado" or "p_alterado" not in p:
            continue
        p["contorno"] = max(p["borde"], respaldo_ovalado(color, p["region"]))


def borde_rectangular(gris, caja):
    x0, y0, x1, y1 = caja
    alto, ancho = gris.shape
    b = 6
    dx, dy = (x1 - x0) // 4, (y1 - y0) // 4
    xs, ys = slice(x0 + dx, x1 - dx), slice(y0 + dy, y1 - dy)
    lados = (
        (gris[y0:y0+b, xs], gris[max(0,y0-b):y0, xs]),
        (gris[y1-b:y1, xs], gris[y1:min(alto,y1+b), xs]),
        (gris[ys, x0:x0+b], gris[ys, max(0,x0-b):x0]),
        (gris[ys, x1-b:x1], gris[ys, x1:min(ancho,x1+b)]),
    )
    diferencias = sorted(
        abs(float(np.median(i)) - float(np.median(e)))
        for i, e in lados if i.size and e.size
    )
    return diferencias[-2] if len(diferencias) >= 2 else 0.0


def revisar_conjunto(img, base, clasificador):
    filtradas = [
        p for p in base
        if "contorno" not in p or p["contorno"] >= 0.01 or p["confianza"] >= 0.95
    ]
    propuestas, rasgos = [], []
    for extra in candidatas(img):
        if extra["respaldo"] < 4:
            break
        if any(revisor.iou(extra["region"], p["region"]) >= 0.3 for p in filtradas):
            continue
        vector = revisor.rasgos_region(img, extra["region"])
        if vector is not None:
            propuestas.append(extra)
            rasgos.append(vector)
    if not rasgos:
        return filtradas
    columna = list(clasificador.classes_).index(revisor.TIPOS.index("desenfoque"))
    aprobadas = [
        p for p, prob in zip(propuestas, clasificador.predict_proba(rasgos)[:, columna])
        if prob >= 0.8
    ]
    return combinar(filtradas, aprobadas, 4)
