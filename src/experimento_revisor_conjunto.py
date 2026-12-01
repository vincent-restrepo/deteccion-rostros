"""E46: compara el revisor original con las dos variantes combinadas."""
import argparse
import json
import random
import sys

import cv2

from experimento_desenfoque import medir
from experimento_tapado import cargar_modelo, leer_imagen, predecir
from ediciones import editar
import revisor
from revisor_variantes import revisar_conjunto


def segunda_semilla(datos):
    azar = random.Random(37)
    limpias = [d for d in datos if not d["regiones"] and d["caras_sin_editar"]]
    if len(limpias) <= 70:
        raise ValueError("Se requieren más de 70 fotos limpias anotadas.")
    azar.shuffle(limpias)
    for i, dato in enumerate(limpias):
        img = leer_imagen(dato)
        if i >= 70:
            yield dato, img
            continue
        cara = azar.choice(dato["caras_sin_editar"])
        tipo = "desenfoque" if i < 35 else "tapado"
        parametros = {
            "margen": round(azar.uniform(0, 0.35), 3),
            "forma": "ovalo" if azar.random() < 0.4 else "rect",
        }
        if tipo == "desenfoque":
            parametros["fuerza"] = round(azar.uniform(0.4, 2.0), 3)
        else:
            parametros["color"] = azar.choice(["negro", "blanco", "promedio"])
        caja = editar(img, cara, tipo, **parametros)
        if caja is None:
            raise ValueError("La caja facial anotada no produjo una edición.")
        ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, azar.randint(70, 98)])
        if not ok:
            raise ValueError("No se pudo codificar una foto editada.")
        img = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        yield dict(dato, regiones=[{"region": caja, "tipo": tipo, "params": parametros}]), img


def evaluar_app(datos, modelo):
    import reconocer_transformacion as rt

    rt._MODELO = modelo
    base, variante = [], []
    for i, dato in enumerate(datos[300::5], 1):
        img = leer_imagen(dato)
        for experimental, muestras in ((False, base), (True, variante)):
            dibujada, regiones = rt.reconocer(img, experimental=experimental)
            assert dibujada.shape == img.shape
            muestras.append((dato["regiones"], regiones, []))
        if i % 15 == 0:
            print(f"{i}/60", file=sys.stderr, flush=True)

    amplia = cv2.resize(leer_imagen(datos[300]), (1920, 1080))
    o, cajas = rt.reconocer(amplia, experimental=True)
    assert o.shape == amplia.shape
    if not cajas:
        raise ValueError("La verificación de coordenadas requiere una predicción.")
    for r in cajas:
        x0, y0, x1, y1 = r["region"]
        assert 0 <= x0 < x1 <= 1920 and 0 <= y0 < y1 <= 1080
    return {
        "base": medir(base),
        "experimental": medir(variante),
        "prueba_1920": {"cajas_en_limites": len(cajas)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modos = parser.add_mutually_exclusive_group()
    modos.add_argument("--segunda-semilla", action="store_true")
    modos.add_argument("--app", action="store_true", help="Comprueba la variante por el flujo de la app (E47)")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    datos = revisor.cargar("val", 600)
    if len(datos) != 600:
        raise SystemExit("E46 requiere 600 imágenes de validación.")
    modelo = cargar_modelo()
    if args.app:
        print(json.dumps(evaluar_app(datos, modelo), ensure_ascii=False, indent=2))
        return
    base, conjunta = [], []
    casos = segunda_semilla(datos[300:]) if args.segunda_semilla else ((d, leer_imagen(d)) for d in datos[300:])
    for i, (dato, img) in enumerate(casos, 1):
        reales, originales = predecir(dato, modelo, img)
        base.append((reales, originales, []))
        conjunta.append((reales, revisar_conjunto(img, originales, modelo["m2"]), []))
        if i % 50 == 0:
            print(f"{i} fotos procesadas", file=sys.stderr, flush=True)
    print(json.dumps({"base": medir(base), "conjunta": medir(conjunta)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
