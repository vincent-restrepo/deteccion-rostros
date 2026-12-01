"""E39: simulación del suavizado de las cajas de la app.
Se toman fotos fijas de `val` (cara principal, una sola cara) y se mueven con una transformación suave conocida (traslación y escala sinusoidales
alrededor de la cara) para hacer un «video» de 8 s a 20 cuadros/s; la caja verdadera se conoce por construcción. El flujo óptico corre de verdad
sobre esos cuadros. La detección NO se corre: cada 0,4 s llega (con 0,3 s de latencia) la caja verdadera de ese instante con un error muestreado de
las detecciones reales de E38 (datos/cache_cajas_margen_val.pkl: pares detector–etiqueta de `val`).
Variantes: V0 = comportamiento anterior (Seguimiento con alfa 0,5, la caja salta a cada detección, el flujo solo traslada);
V1 = Seguimiento con alfa 1 + CajasVivas sin escala; V2 = V1 + escala en el flujo.
Uso:  .venv/bin/python src/prueba_seguimiento.py ajuste              (24 secuencias, semilla 1: rejilla de K_ACERCAR y BETA)
      .venv/bin/python src/prueba_seguimiento.py final K BETA        (60 secuencias distintas, semilla 2, con los valores ya fijados)
No usa `test`. Las imágenes son fotos de datasets públicos, solo locales; no se guarda ningún cuadro."""
import sys, os, json, pickle, random, math
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("REVISOR_V2", "1")
import app_blur as A
from conjunto_principal import cargar
from medir_margen_caja import escondido, iou

FPS = 20; SEG = 8; N = FPS * SEG; CADA = 8; LATENCIA = 6; CALENTAR = 24   # una detección cada 0,4 s, llega 0,3 s tarde; se descartan los primeros 1,2 s
W = 960; WQ = 480                                                        # ancho del cuadro de la app (en coordenadas de caja) y ancho del gris que ve el flujo óptico
ESCENARIOS = (("lento", 0.3, 6.0, 0.10), ("medio", 0.6, 4.0, 0.15), ("rapido", 1.0, 2.5, 0.20))   # (nombre, amplitud en anchos de cara, periodo en s, amplitud de escala)


def ruido_detector():
    """Pares (ex, ey, ew, eh) del detector real contra la etiqueta: desfase del centro en unidades de la cara y log de la razón de tamaño."""
    out = []
    for d in pickle.load(open("datos/cache_cajas_margen_val.pkl", "rb")):
        pr = d["principal"]; c = [p for p in d["pred"] if iou(p, pr) >= 0.5]
        if not c: continue
        p = max(c, key=lambda q: iou(q, pr))
        out.append(((p[0] + p[2] / 2 - pr[0] - pr[2] / 2) / pr[2], (p[1] + p[3] / 2 - pr[1] - pr[3] / 2) / pr[3], math.log(p[2] / pr[2]), math.log(p[3] / pr[3])))
    return out


def imagenes(semilla, n, excluir=()):
    L = [m for m in cargar("val") if len(m["cajas"]) == 1 and m["principal"][3] >= 96 and m["ruta"] not in excluir]
    random.Random(semilla).shuffle(L); out = []
    for m in L:
        im = cv2.imread(m["ruta"])
        if im is None: continue
        H0, W0 = im.shape[:2]; k = W / W0; x, y, w, h = (v * k for v in m["principal"])
        if H0 * k < 300 or w > 0.35 * W or x < 0.3 * w or y < 0.3 * h or x + 1.3 * w > W or y + 1.3 * h > H0 * k: continue   # la cara debe caber con holgura al moverse
        out.append((m["ruta"], cv2.resize(im, (W, int(H0 * k))), (x, y, w, h)))
        if len(out) == n: break
    return out


def secuencia(img, caja, esc, rng):
    """Devuelve (cuadros grises de 480 px, cajas verdaderas por cuadro en coordenadas de 960 px)."""
    x, y, w, h = caja; cx, cy = x + w / 2, y + h / 2; _, amp, per, ae = esc
    fx, fy, fs = (rng.uniform(0, 2 * math.pi) for _ in range(3)); gris = cv2.cvtColor(cv2.resize(img, (WQ, int(img.shape[0] * WQ / W))), cv2.COLOR_BGR2GRAY)
    q = WQ / W; frames = []; gts = []
    for t in range(N):
        tt = t / FPS; dx = amp * w * math.sin(2 * math.pi * tt / per + fx); dy = 0.5 * amp * h * math.sin(2 * math.pi * tt * 1.3 / per + fy)
        s = 1 + ae * math.sin(2 * math.pi * tt / (per * 1.2) + fs)
        M = np.array([[s, 0, (cx + dx) * q - s * cx * q], [0, s, (cy + dy) * q - s * cy * q]], np.float32)   # escala alrededor de la cara y traslación
        frames.append(cv2.warpAffine(gris, M, (gris.shape[1], gris.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        gts.append((cx + dx - s * w / 2, cy + dy - s * h / 2, s * w, s * h))
    return frames, gts


def deteccion(gt, ruido, rng):
    ex, ey, ew, eh = rng.choice(ruido); x, y, w, h = gt; cx, cy = x + w / 2 + ex * w, y + h / 2 + ey * h; w2, h2 = w * math.exp(ew), h * math.exp(eh)
    return (cx - w2 / 2, cy - h2 / 2, w2, h2)


def correr(variante, frames, gts, shape, dets, K, BETA):
    """Reproduce lo que hacen hilo_deteccion y bucle con cuadros sintéticos. Devuelve la caja mostrada en cada cuadro (o None)."""
    pq = WQ / W
    if variante == "V0": seg = A.Seguimiento(alfa=0.5)
    else: seg = A.Seguimiento(alfa=1.0); cv = A.CajasVivas(beta=BETA, k=K, escala=(variante == "V2"))
    cajas = []; v = 0; ver = -1; vivas = []; prev = None; out = []
    for t in range(N):
        if t in dets: cajas = [tuple(p.caja) for p in seg.actualizar([dets[t]])]; v += 1
        cur = frames[t]
        if variante == "V0":
            if v != ver or prev is None: vivas, ver = cajas, v
            else: vivas = A.mover(prev, cur, vivas, pq, escala=False)
            mostrar = vivas
        else: mostrar = cv.paso(prev, cur, pq, cajas, v)
        prev = cur; out.append(mostrar[0] if mostrar else None)
    return out


def metricas(salida, gts, shape):
    cov = []; ep = []; es = []; cs = []
    for t in range(CALENTAR, N):
        g = gts[t]; b = salida[t]
        gm = np.zeros(shape, np.uint8); x0, y0 = max(0, int(round(g[0]))), max(0, int(round(g[1]))); gm[y0:max(y0, int(round(g[1] + g[3]))), x0:max(x0, int(round(g[0] + g[2])))] = 1
        a = max(1, int(gm.sum()))
        if b is None: cov.append(0.0); continue
        e = escondido(shape, b, A.MARGEN_OVALO, True); cov.append(float((e & gm).sum()) / a)
        ep.append(math.hypot((b[0] + b[2] / 2 - g[0] - g[2] / 2) / g[2], (b[1] + b[3] / 2 - g[1] - g[3] / 2) / g[3])); es.append(abs(math.log(b[2] / g[2])))
        cs.append((b[0] + b[2] / 2, b[1] + b[3] / 2, g[2]))
    tem = [math.hypot(cs[i][0] - 2 * cs[i - 1][0] + cs[i - 2][0], cs[i][1] - 2 * cs[i - 1][1] + cs[i - 2][1]) / cs[i][2] for i in range(2, len(cs))]
    return {"cobertura": float(np.mean(cov)), "frac95": float(np.mean(np.array(cov) >= 0.95)), "err_pos": float(np.mean(ep)) if ep else None,
            "err_tam": float(np.mean(es)) if es else None, "temblor": float(np.mean(tem)) if tem else None}


def evaluar(imgs, ruido, variantes, K, BETA, semilla):
    rng = random.Random(semilla); res = {v: [] for v in variantes}
    for i, (ruta, img, caja) in enumerate(imgs):
        esc = ESCENARIOS[i % 3]; frames, gts = secuencia(img, caja, esc, rng); shape = (int(img.shape[0]), W)
        dets = {t + LATENCIA: deteccion(gts[t], ruido, rng) for t in range(0, N - LATENCIA, CADA)}
        for v in variantes:
            m = metricas(correr(v, frames, gts, shape, dets, K, BETA), gts, shape); m["escenario"] = esc[0]; res[v].append(m)
    return res


def resumen(res):
    out = {}
    for v, ms in res.items():
        d = {k: round(float(np.mean([m[k] for m in ms if m[k] is not None])), 4) for k in ("cobertura", "frac95", "err_pos", "err_tam", "temblor")}
        d["por_escenario"] = {e: {k: round(float(np.mean([m[k] for m in ms if m["escenario"] == e and m[k] is not None])), 4) for k in ("cobertura", "frac95", "temblor")} for e, *_ in ESCENARIOS}
        out[v] = d
    return out


if __name__ == "__main__":
    modo = sys.argv[1] if len(sys.argv) > 1 else ""; ruido = ruido_detector(); print("pares de ruido del detector:", len(ruido), flush=True)
    if modo == "ajuste":
        imgs = imagenes(1, 24); print("secuencias de ajuste:", len(imgs), flush=True)
        print("V0", json.dumps(resumen(evaluar(imgs, ruido, ["V0"], 0, 0, 11))["V0"], ensure_ascii=False), flush=True)
        for K in (0.3, 0.5, 0.8):
            for B in (0.3, 0.5, 0.7):
                print(f"V2 K={K} BETA={B}", json.dumps(resumen(evaluar(imgs, ruido, ["V2"], K, B, 11))["V2"], ensure_ascii=False), flush=True)
    elif modo == "final":
        K, B = float(sys.argv[2]), float(sys.argv[3]); usadas = {r for r, _, _ in imagenes(1, 24)}; imgs = imagenes(2, 60, excluir=usadas)
        print("secuencias finales:", len(imgs), "K", K, "BETA", B, flush=True)
        for v, d in resumen(evaluar(imgs, ruido, ["V0", "V1", "V2"], K, B, 22)).items(): print(v, json.dumps(d, ensure_ascii=False), flush=True)
    else: sys.exit("Uso: prueba_seguimiento.py ajuste | final K BETA")
