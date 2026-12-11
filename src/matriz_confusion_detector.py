"""Matriz de confusión del detector de la cara principal: «¿este grupo de cajas es una cara?» (cara / no cara).
La unidad es el GRUPO de cajas candidatas que el segundo paso (boosting) decide aceptar o descartar; es el único lugar del detector
donde existen «no cara» verdaderas (grupos que de verdad no son cara y se descartan). Un grupo es cara real si su caja coincide con una
cara marcada (IoU >= 0,5). Se aceptan los grupos con probabilidad >= umbral (el de la app, 0,1). Sin el tope de 3 caras.
Reglas iguales a la evaluación de la app: imagen a 800 px de ancho; un grupo que cae sobre una cara marcada de menos de 48 px (IoU >= 0,3)
y no coincide con una grande no cuenta; las caras marcadas de 48 px o más que ningún grupo cubrió se suman como «cara real, descartada»
(el detector ni siquiera las propuso: se anotan aparte). Solo escribe números. Usa «val» (la prueba final «test» no se toca).
Uso:  PROCESOS_EVAL=3 .venv/bin/python src/matriz_confusion_detector.py [modelo=modelos/fusion_rapido.pkl] [umbral=0.1] [imgs_por_dataset=150] [semilla=1]"""
import sys, os, random, json, collections
import cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conjunto_principal import cargar
from evaluar_principal import iou, ANCHO, PROCESOS
import detector_fusion as df
MIN_SEC = 48; _m = {}

def _modelo(ruta):
    if ruta not in _m:
        import joblib; o = joblib.load(ruta)
        usar = set(o["fuentes"]); orden = tuple(o.get("orden_fuentes", df.FUENTES))
        if "lbp_propia" in usar: import cascada_lbp; cascada_lbp.cargar_modelo()
        _m[ruta] = (o["clf"], usar, bool(o.get("extra", False)), orden, o.get("correccion"))
    return _m[ruta]

def una(args):
    ruta_modelo, umbral, m = args; clf, usar, extra, orden, tabla = _modelo(ruta_modelo); im = cv2.imread(m["ruta"])
    if im is None: return None
    H, W = im.shape[:2]; esc = min(1.0, ANCHO / W)
    g = cv2.cvtColor(cv2.resize(im, (int(W * esc), int(H * esc))) if esc < 1 else im, cv2.COLOR_BGR2GRAY)
    cs = df.candidatas(g, usar); cs = df.corregir(cs, tabla) if tabla else cs; gr = df.agrupar(cs, g, extra, orden)
    cajas = m["cajas"]; grandes = [c for c in cajas if c[3] >= MIN_SEC]; chicas = [c for c in cajas if c[3] < MIN_SEC]; c = collections.Counter(); cubierta = set()
    if gr:
        p = clf.predict_proba(np.array([f for _, f in gr]))[:, 1]
        for (caja, _), pp in zip(gr, p):
            b = tuple(int(v / esc) for v in caja); mejor = max(((iou(b, t), k) for k, t in enumerate(grandes)), default=(0, None))
            if mejor[0] >= 0.5: real = 1; cubierta.add(mejor[1])
            elif any(iou(b, t) >= 0.3 for t in chicas): continue
            else: real = 0
            c[(real, int(pp >= umbral))] += 1
    c[(1, 0, "nunca_propuesta")] += sum(1 for k in range(len(grandes)) if k not in cubierta)
    return dict(c)

if __name__ == "__main__":
    a = sys.argv[1:]; modelo = a[0] if a else "modelos/fusion_rapido.pkl"; umbral = float(a[1]) if len(a) > 1 else 0.1; n = int(a[2]) if len(a) > 2 else 150; sem = int(a[3]) if len(a) > 3 else 1
    todo = cargar("val"); elegidos = []
    for d in ("wider", "openimages"):
        xs = [m for m in todo if m["dataset"] == d]; random.Random(sem).shuffle(xs); elegidos += xs[:n]
    tot = collections.Counter()
    with ProcessPoolExecutor(PROCESOS) as ex:
        for r in ex.map(una, [(modelo, umbral, m) for m in elegidos], chunksize=4):
            for k, v in (r or {}).items(): tot[k] += v
    tn, fp, fn_d, tp = tot[(0, 0)], tot[(0, 1)], tot[(1, 0)], tot[(1, 1)]; nunca = tot[(1, 0, "nunca_propuesta")]
    res = {"modelo": modelo, "umbral": umbral, "imagenes": len(elegidos), "matriz_grupos": {"cara_real": {"dijo_cara": tp, "dijo_no_cara": fn_d + nunca}, "no_cara_real": {"dijo_cara": fp, "dijo_no_cara": tn}},
           "detalle": {"cara_descartada_por_el_clasificador": fn_d, "cara_que_nadie_propuso": nunca},
           "recall": round(tp / max(1, tp + fn_d + nunca), 3), "precision": round(tp / max(1, tp + fp), 3), "falsos_positivos_por_imagen": round(fp / max(1, len(elegidos)), 3)}
    print(json.dumps(res, ensure_ascii=False, indent=1))
