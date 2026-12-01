"""E38: ¿cuánto de la cara esconde la app y cuánto tapa de más, según el margen de la caja?
Detecta con el detector de la app (fusion_rapido, umbral 0,1, 640 px) sobre `val` de la cara principal, y para cada margen construye la misma región
que la app (ediciones.region; elipse inscrita para desenfoque/tapado/ruido, rectángulo alineado a bloque 16 para pixelado) y la compara con la caja etiquetada.
Uso:  .venv/bin/python src/medir_margen_caja.py [val]      (la división «test» no se usa: es la prueba final)
Las cajas detectadas se guardan en datos/cache_cajas_margen_val.pkl (fuera de git) para repetir sin volver a detectar."""
import sys, os, json, pickle, time
import cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conjunto_principal import cargar
from ediciones import region
ANCHO = 640; UMBRAL = 0.1; MODELO = "modelos/fusion_rapido.pkl"; CACHE = "datos/cache_cajas_margen_val.pkl"
MARGENES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
_f = None

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); u = a[2] * a[3] + b[2] * b[3] - i
    return i / u if u else 0

def detectar(m):
    """Igual que hilo_deteccion de la app: gris a 640 px de ancho (INTER_AREA), detector combinado, cajas a la escala original."""
    global _f
    if _f is None:
        from detector_fusion import cargar_detector; _f = cargar_detector(UMBRAL, MODELO)
    im = cv2.imread(m["ruta"])
    if im is None: return None
    H, W = im.shape[:2]; ef = min(1.0, ANCHO / W); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    gf = cv2.resize(g, (int(W * ef), int(H * ef)), interpolation=cv2.INTER_AREA)
    return {"ruta": m["ruta"], "dataset": m["dataset"], "forma": (H, W), "principal": m["principal"],
            "pred": [tuple(int(v / ef) for v in c[:4]) for c in _f(gf)]}

def escondido(forma, caja, margen, ovalo):
    """Máscara (H×W) de lo que la app esconde con ese margen, calcada de ediciones.editar."""
    H, W = forma; m = np.zeros((H, W), np.uint8)
    x0, y0, x1, y1 = region(forma, caja, margen, None if ovalo else 16)
    if x1 <= x0 or y1 <= y0: return m
    if ovalo: cv2.ellipse(m, ((x0 + x1) // 2, (y0 + y1) // 2), (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2)), 0, 0, 360, 1, -1)
    else: m[y0:y1, x0:x1] = 1
    return m

def medir(d):
    pr = d["principal"]; cand = [p for p in d["pred"] if iou(p, pr) >= 0.5]
    if not cand: return None
    p = max(cand, key=lambda q: iou(q, pr)); H, W = d["forma"]
    gt = np.zeros((H, W), np.uint8); x, y, w, h = pr; gt[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = 1
    area = max(1, int(gt.sum())); out = {}
    for mg in MARGENES:
        for nombre, ov in (("ovalo", True), ("rect", False)):
            e = escondido((H, W), p, mg, ov); out[(nombre, mg)] = (float((e & gt).sum()) / area, float(e.sum()) / area)
    return d["dataset"], out

if __name__ == "__main__":
    div = sys.argv[1] if len(sys.argv) > 1 else "val"
    if div != "val": sys.exit("Solo «val»: «test» es la prueba final.")
    if os.path.exists(CACHE): dets = pickle.load(open(CACHE, "rb")); print("cajas detectadas leídas de", CACHE, flush=True)
    else:
        L = cargar("val"); t0 = time.time()
        with ProcessPoolExecutor(3) as ex: dets = [r for r in ex.map(detectar, L, chunksize=8) if r]
        pickle.dump(dets, open(CACHE, "wb")); print(f"detección: {len(dets)} imágenes, {time.time() - t0:.0f} s", flush=True)
    res = [r for r in (medir(d) for d in dets) if r]; print("imágenes de val:", len(dets), "| con la cara principal detectada:", len(res), flush=True)
    for ds in ("wider", "openimages"):
        xs = [o for d, o in res if d == ds]; ndet = sum(1 for d in dets if d["dataset"] == ds)
        print(f"\n== {ds}: {len(xs)} de {ndet} imágenes con la cara principal detectada")
        print("forma  margen  cobertura_media  >=0.95   >=0.90   exceso_medio  exceso_mediana")
        for nombre in ("ovalo", "rect"):
            for mg in MARGENES:
                c = np.array([o[(nombre, mg)][0] for o in xs]); e = np.array([o[(nombre, mg)][1] for o in xs])
                print(f"{nombre:5s}  {mg:5.2f}   {c.mean():.3f}            {np.mean(c >= .95):.3f}    {np.mean(c >= .90):.3f}    {e.mean():.2f}          {np.median(e):.2f}")
