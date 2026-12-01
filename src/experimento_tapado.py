"""E44: prueba de contorno ovalado en candidatas de tapado del bosque."""
import argparse
import json
import pickle

import cv2

import revisor_combinado as combinado
import revisor
from revisor_variantes import borde_rectangular, puntuar
from experimento_desenfoque import medir


def metr(muestras, rasgo=None, umbral=0, confianza=2):
    return medir([
        (reales, [p for p in pred if rasgo not in p or p[rasgo] >= umbral or p.get("confianza", 0) >= confianza], [])
        for reales, pred in muestras
    ])


def cargar_modelo():
    with open(revisor.MODELO, "rb") as archivo:
        mod = pickle.load(archivo)
    for bosque in mod["m1"], mod["m2"]:
        bosque.n_jobs = 1
    return mod


def leer_imagen(dato):
    img = cv2.imread(dato["ruta"])
    if img is None:
        raise ValueError(f"No se pudo leer {dato['ruta']}")
    return img


def predecir(dato, modelo, img=None):
    img = leer_imagen(dato) if img is None else img
    pred = combinado.revisar(img, modelo)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for p in pred:
        if p["tipo"] == "tapado" and "p_alterado" in p:
            p["borde"] = borde_rectangular(gris, p["region"])
    puntuar(img, pred)
    return dato["regiones"], pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibracion", help="Predicciones opcionales de E43, en JSONL")
    parser.add_argument("--solo-calibracion", action="store_true")
    args = parser.parse_args()
    datos = revisor.cargar("val", 600)
    if len(datos) != 600:
        raise SystemExit("Se requieren 600 fotos v2.")
    if args.calibracion:
        with open(args.calibracion, encoding="utf-8") as archivo:
            muestras = [json.loads(l) for l in archivo]
        if len(muestras) != 150:
            raise SystemExit("Se requieren 150 predicciones de calibración.")
        for (reales, pred), dato in zip(muestras, datos[:150]):
            if reales != dato["regiones"]:
                raise SystemExit("El orden de calibración no coincide con el paquete.")
            puntuar(leer_imagen(dato), pred)
            for p in pred:
                if "contorno" not in p:
                    p.pop("borde", None)
    else:
        modelo = cargar_modelo()
        muestras = [predecir(dato, modelo) for dato in datos[:150]]


    base = metr(muestras)
    aciertos = base["por_tipo"]["tapado"]["tipo_correcto"]
    umbrales = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 4, 5, 8, 10, 15, 20)
    rectangular = {u: metr(muestras, "borde", u) for u in umbrales}
    ovalado = {u: metr(muestras, "contorno", u) for u in umbrales}
    respaldos = {
        (u, c): metr(muestras, "contorno", u, c)
        for u in umbrales for c in (0.55, 0.65, 0.75, 0.85, 0.95, 2)
    }
    aptos = [
        (parametros, m) for parametros, m in respaldos.items()
        if m["por_tipo"]["tapado"]["tipo_correcto"] >= aciertos
        and m["falsas"] < base["falsas"]
        and m["sin_edicion_con_alarma"] <= base["sin_edicion_con_alarma"]
    ]
    seleccion = min(aptos, key=lambda x: x[1]["falsas"])[0] if aptos else None
    informe = {
        "calibracion": {
            "base": base, "rectangular": rectangular, "ovalado": ovalado,
            "con_respaldo": {f"{u},{c}": m for (u, c), m in respaldos.items()},
        },
        "seleccion": seleccion,
    }
    if seleccion is not None and not args.solo_calibracion:
        umbral, confianza = seleccion
        if args.calibracion:
            modelo = cargar_modelo()
        reserva = [predecir(dato, modelo) for dato in datos[300:]]
        informe["reserva"] = {"base": metr(reserva), "ovalado": metr(reserva, "contorno", umbral, confianza)}
    print(json.dumps(informe, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
