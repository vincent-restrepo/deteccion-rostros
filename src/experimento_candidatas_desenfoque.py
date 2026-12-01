"""E45: candidatas multiescala de desenfoque, evaluadas sobre calibración v2."""
import argparse
import json
import pickle

import cv2

import revisor_combinado as combinado
import revisor
from revisor_variantes import candidatas, combinar
from experimento_desenfoque import medir


def comprobar(modelo, umbral, confianza):
    """Evalúa pares donde la regla puede cambiar el resultado; fuera de ellos el delta es cero."""
    datos = revisor.cargar("val", 600)
    if len(datos) != 600:
        raise SystemExit("La comprobación requiere 600 imágenes de validación.")
    columna = list(modelo["m2"].classes_).index(revisor.TIPOS.index("desenfoque"))
    base, variante = [], []
    for dato in datos[300:]:
        img = cv2.imread(dato["ruta"])
        if img is None:
            raise ValueError(f"No se pudo leer {dato['ruta']}")
        propuestas, rasgos = [], []
        for extra in candidatas(img):
            if extra["respaldo"] < umbral:
                break
            vector = revisor.rasgos_region(img, extra["region"])
            if vector is not None:
                propuestas.append(extra)
                rasgos.append(vector)
        if not rasgos:
            continue
        aprobadas = [
            p for p, prob in zip(propuestas, modelo["m2"].predict_proba(rasgos)[:, columna])
            if prob >= confianza
        ]
        if not aprobadas:
            continue
        pred = combinado.revisar(img, modelo)
        nuevas = combinar(pred, aprobadas, umbral)
        if len(nuevas) == len(pred):
            continue
        verdaderas = dato["regiones"]
        base.append((verdaderas, pred, []))
        variante.append((verdaderas, nuevas, []))
    return {
        "imagenes": 300, "imagenes_con_cambios": len(base),
        "base_en_imagenes_con_cambios": medir(base) if base else None,
        "variante_en_imagenes_con_cambios": medir(variante) if variante else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibracion", help="Predicciones opcionales del combinado, en JSONL")
    parser.add_argument("--comprobar", action="store_true", help="Ejecuta E45 con los cortes ya congelados")
    args = parser.parse_args()
    with open(revisor.MODELO, "rb") as archivo:
        modelo = pickle.load(archivo)
    for bosque in modelo["m1"], modelo["m2"]:
        bosque.n_jobs = 1
    if args.comprobar:
        print(json.dumps(comprobar(modelo, 4, 0.8), ensure_ascii=False, indent=2))
        return
    datos = revisor.cargar("val", 150)
    if len(datos) != 150:
        raise SystemExit("E45 requiere 150 imágenes de calibración.")
    if args.calibracion:
        with open(args.calibracion, encoding="utf-8") as archivo:
            previas = [json.loads(l) for l in archivo]
        if len(previas) != len(datos):
            raise SystemExit("El número de predicciones no coincide con el paquete.")
    muestras = []
    candidatas_clasificables = []
    rasgos = []
    cobertura = {"rectangulo": [0, 0], "ovalo": [0, 0]}
    for i, dato in enumerate(datos):
        img = cv2.imread(dato["ruta"])
        if img is None:
            raise ValueError(f"No se pudo leer {dato['ruta']}")
        reales = dato["regiones"]
        if args.calibracion:
            anotaciones, base = previas[i]
            if anotaciones != reales:
                raise SystemExit("El orden de las predicciones no coincide con el paquete.")
        else:
            base = combinado.revisar(img, modelo)
        extras = candidatas(img)
        for extra in extras:
            if extra["respaldo"] < 2 or any(
                revisor.iou(extra["region"], p["region"]) >= 0.3 for p in base
            ):
                continue
            vector = revisor.rasgos_region(img, extra["region"])
            if vector is not None:
                rasgos.append(vector)
                candidatas_clasificables.append(extra)
        for real in reales:
            if real["tipo"] != "desenfoque" or any(
                revisor.iou(real["region"], p["region"]) >= 0.5 for p in base
            ):
                continue
            forma = "ovalo" if real.get("params", {}).get("forma") == "ovalo" else "rectangulo"
            cobertura[forma][0] += 1
            cobertura[forma][1] += any(
                revisor.iou(real["region"], p["region"]) >= 0.5 for p in extras
            )
        muestras.append((reales, base, extras))

    if rasgos:
        columna = list(modelo["m2"].classes_).index(revisor.TIPOS.index("desenfoque"))
        for extra, probabilidad in zip(candidatas_clasificables, modelo["m2"].predict_proba(rasgos)[:, columna]):
            extra["confianza_desenfoque"] = float(probabilidad)

    base = medir(muestras)
    barrido = {
        u: medir([(reales, combinar(pred, extras, u), []) for reales, pred, extras in muestras])
        for u in (0, 0.5, 1, 1.5, 2, 3, 4, 5, 5.5, 6)
    }
    clasificador = {
        f"{u},{c}": medir([(reales, combinar(pred, extras, u, c), []) for reales, pred, extras in muestras])
        for u in (2, 3, 4, 5) for c in (0.35, 0.5, 0.65, 0.8, 0.9)
    }
    aptos = [
        u for u, m in (barrido | clasificador).items()
        if m["por_tipo"]["desenfoque"]["tipo_correcto"] > base["por_tipo"]["desenfoque"]["tipo_correcto"]
        and m["falsas"] <= base["falsas"]
        and m["sin_edicion_con_alarma"] <= base["sin_edicion_con_alarma"]
    ]
    print(json.dumps({"base": base, "barrido": barrido, "clasificador": clasificador, "cobertura": cobertura, "aptos": aptos},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
