"""Compara variantes del revisor en validación v2. Ejecutar desde la raíz."""
import json
import pickle
from pathlib import Path

import cv2
import numpy as np

import revisor_combinado
import analisis_pixeles
import revisor

DESENFOQUE = "desenfoque"
UMBRAL_BASE = 0.95
UMBRALES_CONTORNO = (0.0, 0.25, 0.5, 0.75, 1.0)


def mapas_nitidez(img):
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mapas = []
    for sigma in (0.8, 1.6):
        suave = cv2.GaussianBlur(gris, (0, 0), sigma)
        lap = cv2.Laplacian(suave, cv2.CV_32F)
        mapas.append(np.log1p(cv2.blur(lap * lap, (5, 5))))
    return mapas


def caida_nitidez(mapas, caja):
    """Mide la caída dentro de la caja en al menos la mitad de sus lados visibles."""
    x0, y0, x1, y1 = caja
    alto, ancho = mapas[0].shape
    banda = max(4, min(24, min(x1 - x0, y1 - y0) // 6))
    mx, my = (x1 - x0) // 4, (y1 - y0) // 4
    xs, ys = slice(x0 + mx, x1 - mx), slice(y0 + my, y1 - my)
    lados = [
        ((slice(y0, y0 + banda), xs), (slice(y0 - banda, y0), xs), y0 >= banda),
        ((slice(y1 - banda, y1), xs), (slice(y1, y1 + banda), xs), y1 + banda <= alto),
        ((ys, slice(x0, x0 + banda)), (ys, slice(x0 - banda, x0)), x0 >= banda),
        ((ys, slice(x1 - banda, x1)), (ys, slice(x1, x1 + banda)), x1 + banda <= ancho),
    ]
    caidas = [
        min(float(np.median(m[fuera]) - np.median(m[dentro])) for m in mapas)
        for dentro, fuera, visible in lados if visible
    ]
    return sorted(caidas, reverse=True)[(len(caidas) - 1) // 2] if len(caidas) >= 2 else None


def preparar(muestra, modelo):
    img = cv2.imread(muestra["ruta"])
    if img is None:
        raise ValueError(f"No se pudo leer {muestra['ruta']}")
    propuestas = analisis_pixeles.analizar(img)
    reglas = [r for r in propuestas if r["tipo"] in ("pixelado", "tapado")]
    bosque = revisor.revisar(img, modelo, UMBRAL_BASE)
    base = reglas + [
        b for b in bosque if all(revisor.iou(b["region"], r["region"]) < 0.3 for r in reglas)
    ]
    extras = [p for p in propuestas if p["tipo"] == DESENFOQUE]
    mapas = mapas_nitidez(img)
    for region in base + extras:
        if region["tipo"] == DESENFOQUE:
            region["caida"] = caida_nitidez(mapas, region["region"])
    return muestra["regiones"], base, extras


def filtrar(base, extras, umbral, rescatar):
    def respaldada(region):
        return region["caida"] is not None and region["caida"] >= umbral

    salida = [r for r in base if r["tipo"] != DESENFOQUE or respaldada(r)]
    if rescatar:
        for candidata in extras:
            if respaldada(candidata) and all(
                revisor.iou(candidata["region"], r["region"]) < 0.3 for r in salida
            ):
                salida.append(candidata)
    return salida


def medir(muestras, umbral=None, rescatar=False):
    por_tipo = {t: {"reales": 0, "localizadas": 0, "tipo_correcto": 0} for t in revisor.TIPOS}
    desenfoque_por_forma = {
        forma: {"reales": 0, "sin_caja": 0, "otro_tipo": 0, "tipo_correcto": 0}
        for forma in ("rectangulo", "ovalo")
    }
    falsas_por_tipo = dict.fromkeys(revisor.TIPOS, 0)
    sin_edicion = alarmas = 0
    for reales, base, extras in muestras:
        predicciones = base if umbral is None else filtrar(base, extras, umbral, rescatar)
        if not reales:
            sin_edicion += 1
            alarmas += bool(predicciones)
        for real in reales:
            por_tipo[real["tipo"]]["reales"] += 1
        aciertos = {}

        for pred in predicciones:
            coincidencias = (
                (revisor.iou(pred["region"], real["region"]), i)
                for i, real in enumerate(reales) if i not in aciertos
            )
            iou, indice = max(coincidencias, default=(0, -1))
            if iou < 0.5:
                falsas_por_tipo[pred["tipo"]] += 1
                continue
            aciertos[indice] = pred["tipo"]
            tipo = reales[indice]["tipo"]
            por_tipo[tipo]["localizadas"] += 1
            por_tipo[tipo]["tipo_correcto"] += pred["tipo"] == tipo
        for indice, real in enumerate(reales):
            if real["tipo"] != DESENFOQUE:
                continue
            forma = "ovalo" if real.get("params", {}).get("forma") == "ovalo" else "rectangulo"
            conteo = desenfoque_por_forma[forma]
            conteo["reales"] += 1
            tipo_predicho = aciertos.get(indice)
            if tipo_predicho is None:
                conteo["sin_caja"] += 1
            elif tipo_predicho == DESENFOQUE:
                conteo["tipo_correcto"] += 1
            else:
                conteo["otro_tipo"] += 1
    falsas = sum(falsas_por_tipo.values())
    return {
        "imagenes": len(muestras), "por_tipo": por_tipo, "falsas": falsas,
        "falsas_por_imagen": round(falsas / len(muestras), 3),
        "falsas_por_tipo": falsas_por_tipo, "desenfoque_por_forma": desenfoque_por_forma,
        "sin_edicion": sin_edicion,
        "sin_edicion_con_alarma": alarmas,
    }


def main():
    etiquetas = Path(revisor.CARPETA) / "val" / "etiquetas.jsonl"
    modelo = Path(revisor.MODELO)
    faltan = [str(p) for p in (etiquetas, modelo) if not p.is_file()]
    if faltan:
        raise SystemExit("Faltan archivos: " + ", ".join(faltan))
    muestras = revisor.cargar("val", 300)
    if len(muestras) != 300:
        raise SystemExit("E42 requiere las primeras 300 imágenes de validación v2.")
    with modelo.open("rb") as archivo:
        mod = pickle.load(archivo)
    calibracion = [preparar(m, mod) for m in muestras[:150]]
    comprobacion = [preparar(m, mod) for m in muestras[150:]]
    base_cal = medir(calibracion)
    informe = {"base": {"calibracion": base_cal, "comprobacion": medir(comprobacion)}}
    for nombre, rescatar in (("verificar", False), ("verificar_y_rescatar", True)):
        candidatos = [(u, medir(calibracion, u, rescatar)) for u in UMBRALES_CONTORNO]
        aptos = [
            (u, m) for u, m in candidatos
            if m["falsas"] <= base_cal["falsas"]
            and m["sin_edicion_con_alarma"] <= base_cal["sin_edicion_con_alarma"]
        ]
        informe[nombre] = {"barrido_calibracion": dict(candidatos), "umbral": None}
        if aptos:
            umbral, _ = max(aptos, key=lambda par: (
                par[1]["por_tipo"][DESENFOQUE]["tipo_correcto"], -par[1]["falsas"]
            ))
            informe[nombre].update(umbral=umbral, comprobacion=medir(comprobacion, umbral, rescatar))
    print(json.dumps(informe, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
