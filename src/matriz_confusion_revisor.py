"""Matriz de confusión del revisor combinado (E22/E29): tipo real de cada zona alterada frente al tipo que dijo el revisor.
Una zona real cuenta como localizada si alguna caja del revisor la cubre con IoU >= 0,5; si no, es «no detectada» (falta).
Una caja del revisor que no cubre ninguna zona real es «falsa alarma» (sobra). Solo escribe números: no guarda imágenes.
Uso:  .venv/bin/python src/matriz_confusion_revisor.py [div=val] [hasta=300] [desde=150] [umbral=0.95]
Por defecto, las imágenes 150–300 de val v2 (las de medición de E29; las primeras 150 se usaron para ajustar umbrales)."""
import sys, os, json, pickle, collections
os.environ["REVISOR_V2"] = "1"
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import revisor, revisor_combinado
from revisor import iou, TIPOS, MODELO

FALTA, SOBRA = "no detectada", "falsa alarma"

def matriz(div="val", hasta=300, desde=150, umbral=0.95):
    mod = pickle.load(open(MODELO, "rb")); L = revisor.cargar(div, hasta)[desde:]; c = collections.Counter()
    for x in L:
        pred = revisor_combinado.revisar(cv2.imread(x["ruta"]), mod, umbral); gt = x["regiones"]; usado = set()
        for p in pred:
            m = [(iou(p["region"], g["region"]), j) for j, g in enumerate(gt) if j not in usado]
            if m and max(m)[0] >= 0.5: j = max(m)[1]; usado.add(j); c[(gt[j]["tipo"], p["tipo"])] += 1
            else: c[(SOBRA, p["tipo"])] += 1
        for j, g in enumerate(gt):
            if j not in usado: c[(g["tipo"], FALTA)] += 1
    filas = list(TIPOS) + [SOBRA]; cols = list(TIPOS) + [FALTA]
    return {"imagenes": len(L), "filas_real": filas, "columnas_predicho": cols,
            "matriz": [[c[(f, k)] for k in cols] for f in filas]}

if __name__ == "__main__":
    a = sys.argv[1:]; r = matriz(a[0] if a else "val", int(a[1]) if len(a) > 1 else 300, int(a[2]) if len(a) > 2 else 150, float(a[3]) if len(a) > 3 else 0.95)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    w = max(len(s) for s in r["filas_real"] + r["columnas_predicho"]) + 2
    print("real \\ predicho".ljust(w) + "".join(s.rjust(w) for s in r["columnas_predicho"]))
    for f, fila in zip(r["filas_real"], r["matriz"]): print(f.ljust(w) + "".join(str(v).rjust(w) for v in fila))
