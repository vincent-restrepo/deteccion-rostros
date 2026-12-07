"""Prueba final del detector (E51): mide el detector de la app y sus líneas base, UNA sola vez, en los conjuntos reservados.
Conjuntos (cada uno se reporta por separado, nunca solo promediados):
  wider_test         «test» de datos/division_wider.csv (wider-yolo)
  openimages_test    «test» de datos/division_openimages.csv (las «excluida» no entran)
  wider_val_oficial  WIDER_val de mksaad, sin las 19 imágenes casi repetidas de datos/comprobacion_wider_oficial.csv (D14)
  fddb               las 2.835 imágenes anotadas de Dataset_FDDB/label.txt (x1 y1 x2 y2 -> x y ancho alto)
Las cajas de WIDER_val incluyen las caras marcadas «invalid», igual que wider-yolo (que es WIDER_train con todas sus cajas).
Se cuenta igual que en la validación: imagen a ANCHO_EVAL px (800), IoU >= 0,5.
  - Regla D13 (cara principal): imágenes con 1 a 3 caras y la mayor >= 96 px; mismas cuentas que src/evaluar_principal.py.
  - Regla D1: todas las imágenes con al menos una cara; solo cuentan las caras >= 48 px; mismas cuentas que src/evaluar_caras.py.
Uso (desde la raíz del repo):
  python src/prueba_final.py contar
        Cuenta imágenes y caras de cada conjunto. No corre ningún detector.
  python src/prueba_final.py ensayo <N por dataset> <semilla> <detectores separados por coma>
        Mismo código sobre «val» (no es la prueba final): sirve para comprobar que coincide con evaluar_principal.py.
  python src/prueba_final.py detectar <conjunto|todos> <detector> <principal|todas> --confirmo-una-vez
        Corre el detector y guarda las cajas en datos/prueba_final/ (fuera de git). Se puede cortar y reanudar:
        las imágenes ya hechas no se repiten. «principal» = solo las imágenes de la regla D13; «todas» = también las de D1.
  python src/prueba_final.py resumir <detectores separados por coma>
        Calcula las métricas desde las cajas guardadas, por conjunto y con las dos reglas (incluye F1 sobre las caras >= 48 px).
  python src/prueba_final.py tabla <detectores> ["detector=Nombre;detector2=Nombre2"]
        Las mismas cifras en dos tablas Markdown (D13 y D1): una fila por conjunto y detector, una columna por métrica.
Detectores: los mismos nombres de src/evaluar_principal.py (fusionlbpgiros30_t0.1, fusionrapido_t0.1, dlib_x0, dlib_x1, haar_0grados...).
PROCESOS_EVAL limita los procesos (AGENTS.md: no más de 3)."""
import sys, os, csv, json, time, random
import cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rutas import exigir
from conjunto_principal import DATASETS, MIN_ALTO, MAX_CARAS
from evaluar_principal import detector, iou, ANCHO, PROCESOS

MIN_ALCANCE = 48   # D1
CONJUNTOS = ("wider_test", "openimages_test", "wider_val_oficial", "fddb")
SALIDA = "datos/prueba_final"
MKSAAD = "entradas/wider-mksaad"
GT_VAL = MKSAAD + "/wider_face_split/wider_face_split/wider_face_val_bbx_gt.txt"
FDDB = "entradas/fddb/Dataset_FDDB"

def es_principal(cajas):
    return 1 <= len(cajas) <= MAX_CARAS and max(c[3] for c in cajas) >= MIN_ALTO

def _de_division(dataset, division):
    csv_ruta, leer = DATASETS[dataset]; exigir(csv_ruta, "Falta la división: ver AGENTS.md.")
    return [{"ruta": r["ruta"], "cajas": leer(r["ruta"])} for r in csv.DictReader(open(csv_ruta)) if r["division"] == division]

def _wider_val_oficial():
    exigir(GT_VAL, "Descarga WIDER oficial (mksaad): ver AGENTS.md.")
    exigir("datos/comprobacion_wider_oficial.csv", "Falta la lista de repetidas (D14).")
    fuera = {r["imagen_oficial"].split("/images/", 1)[1] for r in csv.DictReader(open("datos/comprobacion_wider_oficial.csv")) if r["oficial"] == "WIDER_val"}
    L = open(GT_VAL).read().split("\n"); i = 0; out = []
    while i < len(L) and L[i].strip():
        nombre = L[i].strip(); k = int(L[i + 1]); filas = L[i + 2:i + 2 + k]; i += 2 + max(k, 1)   # con 0 caras viene una fila de ceros
        if nombre in fuera: continue
        cajas = [tuple(int(v) for v in f.split()[:4]) for f in filas]
        out.append({"ruta": f"{MKSAAD}/WIDER_val/WIDER_val/images/{nombre}", "cajas": [c for c in cajas if c[2] > 0 and c[3] > 0]})
    return out

def _fddb():
    exigir(FDDB + "/label.txt", "Descarga FDDB: ver AGENTS.md.")
    out = []
    for l in open(FDDB + "/label.txt").read().split("\n"):
        l = l.strip()
        if l.startswith("#"): out.append({"ruta": f"{FDDB}/images/{l[1:].strip()}", "cajas": []})
        elif l and out:
            x1, y1, x2, y2 = (int(float(v)) for v in l.split()[:4])
            if x2 > x1 and y2 > y1: out[-1]["cajas"].append((x1, y1, x2 - x1, y2 - y1))
    return out

def cargar_conjunto(nombre):
    """Lista de {ruta, cajas (x, y, ancho, alto en px de la imagen original)}; incluye imágenes sin caras (D1 las salta)."""
    if nombre == "wider_test": return _de_division("wider", "test")
    if nombre == "openimages_test": return _de_division("openimages", "test")
    if nombre == "wider_val_oficial": return _wider_val_oficial()
    if nombre == "fddb": return _fddb()
    if nombre in ("wider_val", "openimages_val"): return _de_division(nombre.split("_")[0], "val")   # solo para «ensayo»
    sys.exit("Conjunto desconocido: " + nombre)

def elegir(xs, imagenes):
    return [m for m in xs if m["cajas"] and (imagenes == "todas" or es_principal(m["cajas"]))]

# ---------- detectar ----------
def _predecir(args):
    nombre, ruta = args; im = cv2.imread(ruta)
    if im is None: return ruta, None, 0.0
    H, W = im.shape[:2]; esc = min(1.0, ANCHO / W)
    g = cv2.cvtColor(cv2.resize(im, (int(W * esc), int(H * esc))) if esc < 1 else im, cv2.COLOR_BGR2GRAY)
    t0 = time.time(); pred = [[int(v / esc) for v in p[:4]] for p in detector(nombre)(g)]
    return ruta, pred, time.time() - t0

def archivo(conjunto, det): return f"{SALIDA}/pred_{conjunto}_{det}.jsonl"

def detectar(conjunto, det, imagenes, xs=None, arch=None):
    xs = elegir(cargar_conjunto(conjunto), imagenes) if xs is None else xs
    arch = arch or archivo(conjunto, det); os.makedirs(os.path.dirname(arch), exist_ok=True)
    hechas = {json.loads(l)["ruta"] for l in open(arch, encoding="utf-8")} if os.path.exists(arch) else set()
    faltan = [m["ruta"] for m in xs if m["ruta"] not in hechas]
    print(f"{conjunto} {det}: {len(xs)} imágenes ({imagenes}), ya hechas {len(xs) - len(faltan)}, faltan {len(faltan)}", flush=True)
    t0 = time.time(); malas = 0
    with ProcessPoolExecutor(PROCESOS) as ex, open(arch, "a", encoding="utf-8") as f:
        for k, (ruta, pred, seg) in enumerate(ex.map(_predecir, [(det, r) for r in faltan], chunksize=4), 1):
            if pred is None: malas += 1; print("No se pudo leer:", ruta, flush=True); continue
            f.write(json.dumps({"ruta": ruta, "pred": pred, "seg": round(seg, 4)}) + "\n"); f.flush()
            if k % 200 == 0: print(f"  {k}/{len(faltan)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"{conjunto} {det}: listo en {(time.time() - t0) / 60:.1f} min; ilegibles {malas}", flush=True)

# ---------- métricas ----------
def cuenta_d13(cajas, pred):
    """Igual que evaluar_principal.una()."""
    pr = max(cajas, key=lambda c: c[3]); usado = set(); tp = fp = 0
    sec = [c for c in cajas if c is not pr and c[3] >= MIN_ALCANCE]
    for p in pred:
        mejor = max(((iou(p, c), k) for k, c in enumerate(cajas) if k not in usado), default=(0, None))
        if mejor[0] >= 0.5: usado.add(mejor[1]); tp += 1; continue
        if any(iou(p, c) >= 0.3 for c in cajas if c[3] < MIN_ALCANCE): continue
        fp += 1
    ip = next(k for k, c in enumerate(cajas) if c is pr)
    acierta = [k in usado for k in range(len(cajas))]; chica = [c in sec and c[3] < 96 for c in cajas]; grande = [c in sec and c[3] >= 96 for c in cajas]
    return {"principal": int(ip in usado), "sec": sum(1 for k, c in enumerate(cajas) if k in usado and c in sec), "n_sec": len(sec), "tp": tp, "fp": fp,
            "sec_48_96": sum(a and b for a, b in zip(acierta, chica)), "n_sec_48_96": sum(chica), "sec_96": sum(a and b for a, b in zip(acierta, grande)), "n_sec_96": sum(grande)}

def cuenta_d1(cajas, pred):
    """Igual que evaluar_caras.py: solo caras >= 48 px; acertar una más chica se ignora."""
    usado = set(); dentro = [j for j, c in enumerate(cajas) if c[3] >= MIN_ALCANCE]; tp = fp = 0
    for p in pred:
        m = [(iou(p, cajas[j]), j) for j in dentro if j not in usado]
        if m and max(m)[0] >= 0.5: usado.add(max(m)[1]); tp += 1; continue
        if any(iou(p, c) >= 0.3 for j, c in enumerate(cajas) if j not in dentro): continue
        fp += 1
    return {"tp": tp, "fp": fp, "fn": len(dentro) - len(usado),
            "chica": sum(1 for j in usado if cajas[j][3] < 96), "n_chica": sum(1 for j in dentro if cajas[j][3] < 96),
            "grande": sum(1 for j in usado if cajas[j][3] >= 96), "n_grande": sum(1 for j in dentro if cajas[j][3] >= 96)}

def r3(a, b): return round(a / b, 3) if b else None

def prf(cs):
    """Precisión, recall y F1 sobre las caras >= 48 px (cuentas de cuenta_d1): F1 = 2·TP / (2·TP + FP + FN)."""
    tp = sum(r["tp"] for r in cs); fp = sum(r["fp"] for r in cs); fn = sum(r["fn"] for r in cs)
    return {"precision": r3(tp, tp + fp), "recall": r3(tp, tp + fn), "f1": r3(2 * tp, 2 * tp + fp + fn)}

def metricas(xs, preds):
    """xs: imágenes del conjunto; preds: {ruta: (pred, seg)}. Devuelve las métricas D13 y D1 de las imágenes que tienen predicción."""
    out = {}
    d13 = [(cuenta_d13(m["cajas"], preds[m["ruta"]][0]), preds[m["ruta"]][1]) for m in xs if m["ruta"] in preds and es_principal(m["cajas"])]
    if d13:
        x = [a for a, _ in d13]; tp = sum(r["tp"] for r in x); fp = sum(r["fp"] for r in x)
        c48 = prf([cuenta_d1(m["cajas"], preds[m["ruta"]][0]) for m in xs if m["ruta"] in preds and es_principal(m["cajas"])])   # F1 añadido tras E51 (mismas cajas)
        out["D13"] = {"imagenes": len(x), "recall_principal": r3(sum(r["principal"] for r in x), len(x)),
                      "precision_caras_48": c48["precision"], "recall_caras_48": c48["recall"], "f1_caras_48": c48["f1"],
                      "recall_secundarias": r3(sum(r["sec"] for r in x), sum(r["n_sec"] for r in x)),
                      "recall_secundarias_48_96": r3(sum(r["sec_48_96"] for r in x), sum(r["n_sec_48_96"] for r in x)),
                      "recall_secundarias_96": r3(sum(r["sec_96"] for r in x), sum(r["n_sec_96"] for r in x)),
                      "fp_por_imagen": round(fp / len(x), 3), "precision": r3(tp, tp + fp), "seg_por_imagen_deteccion": round(float(np.mean([s for _, s in d13])), 3)}
    d1 = [cuenta_d1(m["cajas"], preds[m["ruta"]][0]) for m in xs if m["ruta"] in preds and m["cajas"]]
    if d1 and len(d1) < sum(1 for m in xs if m["cajas"]):   # corrido solo con «principal»: D1 sobre una parte no vale (E51)
        out["D1"] = "sin cifras: el detector no se corrió con «todas»"
    elif d1:
        tp = sum(r["tp"] for r in d1); fp = sum(r["fp"] for r in d1); fn = sum(r["fn"] for r in d1)
        out["D1"] = {"imagenes": len(d1), "caras_48_o_mas": tp + fn, "recall": r3(tp, tp + fn), "precision": r3(tp, tp + fp), "f1": prf(d1)["f1"],
                     "recall_48_96": r3(sum(r["chica"] for r in d1), sum(r["n_chica"] for r in d1)),
                     "recall_96": r3(sum(r["grande"] for r in d1), sum(r["n_grande"] for r in d1)), "fp_por_imagen": round(fp / len(d1), 3)}
    return out

def leer_preds(conjunto, det, arch=None):
    arch = arch or archivo(conjunto, det)
    if not os.path.exists(arch): return {}
    return {d["ruta"]: (d["pred"], d["seg"]) for d in (json.loads(l) for l in open(arch, encoding="utf-8"))}

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    orden = sys.argv[1]
    if orden == "contar":
        for c in CONJUNTOS:
            xs = cargar_conjunto(c); p = elegir(xs, "principal"); t = elegir(xs, "todas")
            print(f"{c}: {len(xs)} imágenes en la lista; D13 (cara principal) {len(p)}; D1 (con al menos una cara) {len(t)}, "
                  f"caras >= 48 px {sum(1 for m in t for k in m['cajas'] if k[3] >= MIN_ALCANCE)}; sin archivo {sum(1 for m in xs if not os.path.exists(m['ruta']))}", flush=True)
    elif orden == "ensayo":
        n, sem, dets = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(",")
        for c in ("wider_val", "openimages_val"):
            xs = elegir(cargar_conjunto(c), "principal"); random.Random(sem).shuffle(xs); xs = xs[:n]   # misma muestra que evaluar_principal.py val N semilla
            for det in dets:
                arch = f"{SALIDA}/ensayo/pred_{c}_{det}_{n}_{sem}.jsonl"
                if os.path.exists(arch): os.remove(arch)
                detectar(c, det, "principal", xs, arch)
                print(c, det, json.dumps(metricas(xs, leer_preds(c, det, arch)), ensure_ascii=False), flush=True)
    elif orden == "detectar":
        if "--confirmo-una-vez" not in sys.argv:
            sys.exit("Esta es la PRUEBA FINAL (AGENTS.md §4): se corre una sola vez y no se ajusta nada después. "
                     "Antes: E51 escrito en borradores/experimentos.md. Para seguir, agrega --confirmo-una-vez.")
        conj, det, imagenes = sys.argv[2], sys.argv[3], sys.argv[4]
        if imagenes not in ("principal", "todas"): sys.exit("Tercer argumento: principal o todas.")
        for c in (CONJUNTOS if conj == "todos" else (conj,)):
            if c not in CONJUNTOS: sys.exit("Conjunto desconocido: " + c)
            detectar(c, det, imagenes)
    elif orden == "resumir":
        for det in sys.argv[2].split(","):
            for c in CONJUNTOS:
                xs = cargar_conjunto(c); preds = leer_preds(c, det)
                if not preds: print(det, c, "sin predicciones"); continue
                print(det, c, json.dumps(metricas(xs, preds), ensure_ascii=False), flush=True)
    elif orden == "tabla":   # las mismas cifras de «resumir», en tablas Markdown: una fila por conjunto y detector, una columna por métrica
        dets = sys.argv[2].split(","); nombres = dict(a.split("=", 1) for a in sys.argv[3].split(";")) if len(sys.argv) > 3 else {}
        titulo = {"wider_test": "`test` WIDER", "openimages_test": "`test` Open Images", "wider_val_oficial": "`WIDER_val` oficial", "fddb": "FDDB"}
        f = lambda v: "—" if v is None else f"{v:.3f}".replace(".", ",")
        res = {(c, d): metricas(cargar_conjunto(c), leer_preds(c, d)) for c in CONJUNTOS for d in dets}
        print("| Conjunto | Detector | Imágenes | Recall cara principal | Precisión (caras ≥ 48 px) | Recall (caras ≥ 48 px) | F1 (caras ≥ 48 px) | Falsos positivos por imagen |")
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        for c in CONJUNTOS:
            for d in dets:
                m = res[(c, d)].get("D13")
                if m: print(f"| {titulo[c]} | {nombres.get(d, d)} | {m['imagenes']} | {f(m['recall_principal'])} | {f(m['precision_caras_48'])} | {f(m['recall_caras_48'])} | {f(m['f1_caras_48'])} | {f(m['fp_por_imagen'])} |")
        print("\n| Conjunto | Detector | Imágenes | Caras ≥ 48 px | Precisión | Recall | F1 | Recall 48–96 px | Recall ≥ 96 px | Falsos positivos por imagen |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c in CONJUNTOS:
            for d in dets:
                m = res[(c, d)].get("D1")
                if isinstance(m, dict): print(f"| {titulo[c]} | {nombres.get(d, d)} | {m['imagenes']} | {m['caras_48_o_mas']} | {f(m['precision'])} | {f(m['recall'])} | {f(m['f1'])} | {f(m['recall_48_96'])} | {f(m['recall_96'])} | {f(m['fp_por_imagen'])} |")
    else: sys.exit(__doc__)
