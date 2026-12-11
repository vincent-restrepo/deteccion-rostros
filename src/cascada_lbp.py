"""Cascada propia de clasificadores con boosting sobre rasgos LBP multibloque (MB-LBP), al estilo Viola-Jones / opencv_traincascade en modo LBP (D21).
Solo técnicas clásicas: imagen integral, rasgos LBP, AdaBoost suave («Gentle») con tablas de 256 entradas, cascada con rechazo temprano y
ventana deslizante en pirámide. No usa opencv_traincascade (no viene en opencv-python 4.x) ni redes neuronales.

Datos (sin fuga): las imágenes del HOG+SVM propio, hog_svm_cara.partir_train() partes 1 y 2. El «resto» (segundo paso del detector combinado),
val y test no se tocan. Parámetros por defecto = los de opencv_traincascade: ventana 24×24, 20 etapas, acierto ≥ 0,995 y falsas ≤ 0,5 por etapa.

Uso:   python src/cascada_lbp.py entrenar [--semilla 1] [--etapas 20] [--horas-max 3] [--procesos 3] …   (python src/cascada_lbp.py entrenar --help)
       python src/cascada_lbp.py detectar --imagen RUTA [--modelo modelos/cascada_lbp.pkl] [--ancho 640]   (una línea JSON por pantalla)
Como módulo:  from cascada_lbp import cargar_detector; det = cargar_detector(); det(gris) -> [((x, y, ancho, alto), puntaje), …]
Puntaje = etapas superadas + sigmoide del margen en la última etapa evaluada (más etapas superadas ⇒ siempre más puntaje).
Son candidatas las ventanas que superan al menos E − 2 etapas (E = etapas entrenadas): la fuente es permisiva a propósito; el segundo paso filtra."""
import argparse, json, os, sys, time, random
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
RUTA_MODELO = "modelos/cascada_lbp.pkl"
VENT = 24; MARGEN = 0.125          # MARGEN igual que hog_svm_cara: la ventana es la caja de la cara, cuadrada y con 12,5 % de margen
ESCALA = 1.1; PASO = 2; MIN_CARA = 40   # pirámide como detectMultiScale de OpenCV; el ENTRENAMIENTO usa caras desde 40 px, como las Haar del combinado
MIN_CARA_DET = 80   # al DETECTAR se buscan caras desde 80 px: mejor recall de la cara principal y 4 veces más rápido que con 40 (E41, D22)
TOPE = 15; NMS_IOU = 0.3; ETAPAS_MENOS = 2; ANCHO = 640
DENSO_MIN = 0.2   # mientras siga viva más de esta fracción de ventanas, la etapa se evalúa en bloque sobre toda la cuadrícula (mismo resultado, más rápido)
_cache = {}


def rasgos_mblbp(v=VENT):
    """Todos los rasgos MB-LBP de la ventana: rectángulos de 3×3 bloques de bw×bh píxeles en cada posición donde caben (8.464 para 24×24)."""
    return np.array([(x, y, bw, bh) for bw in range(1, v // 3 + 1) for bh in range(1, v // 3 + 1)
                     for y in range(v - 3 * bh + 1) for x in range(v - 3 * bw + 1)], np.int32)


def _codigo(iif, base, stride, x, y, bw, bh):
    """Código LBP (0–255) de un rasgo en muchas ventanas a la vez. iif: imágenes integrales aplanadas y concatenadas; base: índice de la esquina
    de cada ventana en iif; stride: ancho + 1 de la integral de cada ventana (escalar o arreglo). Compara la suma del bloque central con sus 8 vecinos."""
    xs = x + bw * np.arange(4); ys = y + bh * np.arange(4)
    if np.ndim(stride) == 0: P = iif[base[:, None] + (ys[:, None] * stride + xs[None, :]).ravel()[None, :]]
    else: P = iif[base[:, None] + (ys[None, :, None] * stride[:, None, None] + xs[None, None, :]).reshape(len(base), 16)]
    P = P.reshape(-1, 4, 4)
    S = P[:, 1:, 1:] - P[:, :-1, 1:] - P[:, 1:, :-1] + P[:, :-1, :-1]   # sumas de los 9 bloques
    c = S[:, 1, 1]; cod = np.zeros(len(base), np.uint8)
    for k, (i, j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))):   # vecinos en sentido horario
        cod |= ((S[:, i, j] >= c).astype(np.uint8) << (7 - k))
    return cod


def _integrales(parches):
    """Parches (N, 24, 24) -> (iif, base, stride) para _codigo."""
    ii = np.stack([cv2.integral(p) for p in parches]).astype(np.int32) if len(parches) else np.zeros((0, VENT + 1, VENT + 1), np.int32)
    return ii.ravel(), np.arange(len(parches)) * (VENT + 1) ** 2, VENT + 1


def _puntuar(etapas, iif, base, stride):
    """Evalúa la cascada con rechazo temprano. Devuelve (etapas superadas, margen en la última etapa evaluada) por ventana."""
    n = len(base); vivos = np.arange(n); pasadas = np.zeros(n, np.int32); margen = np.zeros(n, np.float32)
    for et in etapas:
        if not len(vivos): break
        b = base[vivos]; st = stride if np.ndim(stride) == 0 else stride[vivos]; s = np.zeros(len(vivos), np.float32)
        for (x, y, bw, bh), lut in zip(et["geo"], et["lut"]): s += lut[_codigo(iif, b, st, x, y, bw, bh)]
        m = s - et["umbral"]; ok = m >= 0; margen[vivos] = m; pasadas[vivos[ok]] += 1; vivos = vivos[ok]
    return pasadas, margen


_VECINOS = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))   # sentido horario, como en _codigo (bit 7 − k)


def _codigos_denso(ii, ny, nx, paso, x, y, bw, bh, cajas_suma):
    """Lo mismo que _codigo, pero para TODAS las ventanas de un nivel a la vez (cuadrícula ny × nx con paso `paso`): suma de bloques bw × bh en
    cada píxel (se calcula una vez por tamaño y nivel y se guarda en cajas_suma) y cortes con paso. Mismo orden de ventanas que _ventanas
    (fila por fila) y mismos códigos (todo en enteros)."""
    B = cajas_suma.get((bw, bh))
    if B is None: B = cajas_suma[(bw, bh)] = ii[bh:, bw:] - ii[:-bh, bw:] - ii[bh:, :-bw] + ii[:-bh, :-bw]
    S = lambda i, j: B[y + i * bh: y + i * bh + paso * (ny - 1) + 1: paso, x + j * bw: x + j * bw + paso * (nx - 1) + 1: paso]
    c = S(1, 1); bits = np.empty((8, ny, nx), bool)
    for k, (i, j) in enumerate(_VECINOS): np.greater_equal(S(i, j), c, out=bits[k])
    return np.packbits(bits, axis=0)[0].ravel()   # la fila 0 queda en el bit 7, como en _codigo


def _puntuar_rapido(etapas, r, paso=PASO):
    """Igual que _puntuar (mismos resultados, bit a bit) sobre la salida de _ventanas: las primeras etapas, con muchas ventanas vivas, se evalúan
    en bloque por nivel (_codigos_denso); cuando quedan pocas, se sigue con _codigo solo sobre las vivas."""
    iif, base, stride, _, _, _, niveles = r; n = len(base); vivos = np.arange(n); pasadas = np.zeros(n, np.int32); margen = np.zeros(n, np.float32)
    cajas_suma = [{} for _ in niveles]; offs = np.cumsum([0] + [ny * nx for _, ny, nx in niveles])
    for et in etapas:
        if not len(vivos): break
        if len(vivos) > DENSO_MIN * n:
            s = np.zeros(n, np.float32)
            for (x, y, bw, bh), lut in zip(et["geo"], et["lut"]):
                for (ii, ny, nx), cs, o in zip(niveles, cajas_suma, offs): s[o:o + ny * nx] += lut[_codigos_denso(ii, ny, nx, paso, x, y, bw, bh, cs)]
            s = s[vivos]
        else:
            b = base[vivos]; st = stride[vivos]; s = np.zeros(len(vivos), np.float32)
            for (x, y, bw, bh), lut in zip(et["geo"], et["lut"]): s += lut[_codigo(iif, b, st, x, y, bw, bh)]
        m = s - et["umbral"]; ok = m >= 0; margen[vivos] = m; pasadas[vivos[ok]] += 1; vivos = vivos[ok]
    return pasadas, margen


def _ventanas(g, min_cara=MIN_CARA, escala=ESCALA, paso=PASO):
    """Ventana deslizante en pirámide. Devuelve iif, base, stride, cajas de las ventanas en coordenadas de g (x, y, lado), para minar
    (nivel, ox, oy) por ventana y las imágenes de cada nivel, y por nivel (integral, ny, nx) para _puntuar_rapido."""
    H, W = g.shape[:2]; s = VENT / (min_cara * (1 + 2 * MARGEN)); bufs, bases, strides, vent, niv, imgs, niveles = [], [], [], [], [], [], []; off = 0
    while True:
        w, h = int(W * s), int(H * s)
        if w < VENT or h < VENT: break
        L = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA); ii = cv2.integral(L).astype(np.int32)
        oy, ox = np.mgrid[0:h - VENT + 1:paso, 0:w - VENT + 1:paso]; niveles.append((ii, oy.shape[0], oy.shape[1])); oy, ox = oy.ravel(), ox.ravel()
        bases.append(off + oy * (w + 1) + ox); strides.append(np.full(len(ox), w + 1, np.int64))
        f = (W / w + H / h) / 2; vent.append(np.stack([ox * W / w, oy * H / h, np.full(len(ox), VENT * f)], 1))
        niv.append(np.stack([np.full(len(ox), len(imgs)), ox, oy], 1)); imgs.append(L); bufs.append(ii.ravel()); off += ii.size; s /= escala
    if not bufs: return None
    return np.concatenate(bufs), np.concatenate(bases), np.concatenate(strides), np.concatenate(vent), np.concatenate(niv), imgs, niveles


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); u = a[2] * a[3] + b[2] * b[3] - i
    return i / u if u else 0


def _cara_de_ventana(v):   # inverso de hog_svm_cara.ventana_de_cara (mismo MARGEN)
    s = v[2] / (1 + 2 * MARGEN); cx, cy = v[0] + v[2] / 2, v[1] + v[2] / 2
    return (int(cx - s / 2), int(cy - s / 2), int(s), int(s))


def detectar(g, cas, tope=TOPE, min_cara=MIN_CARA):
    """Caras en la imagen gris g: [((x, y, ancho, alto), puntaje)], como mucho `tope`, tras NMS (IoU 0,3, se queda el mayor puntaje)."""
    E = len(cas["etapas"]); r = _ventanas(g, min_cara) if E else None
    if r is None: return []
    vent = r[3]; pas, mar = _puntuar_rapido(cas["etapas"], r)
    sel = np.where(pas >= max(1, E - ETAPAS_MENOS))[0]
    if not len(sel): return []
    punt = pas[sel] + 1 / (1 + np.exp(-mar[sel].astype(np.float64))); orden = np.argsort(-punt)[:2000]; out = []
    for i in orden:
        v = tuple(float(t) for t in (vent[sel[i]][0], vent[sel[i]][1], vent[sel[i]][2], vent[sel[i]][2]))
        if all(_iou(v, o[0]) < NMS_IOU for o in out):
            out.append((v, float(punt[i])))
            if len(out) >= tope: break
    return [(_cara_de_ventana(v), p) for v, p in out]


def cargar_modelo(ruta=RUTA_MODELO):
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"Falta {ruta} (fuente lbp_propia). Cómo entrenarla: python src/cascada_lbp.py entrenar")
    if ruta not in _cache:
        import joblib; _cache[ruta] = joblib.load(ruta)
    return _cache[ruta]


def cargar_detector(ruta=RUTA_MODELO, tope=TOPE, min_cara=None):
    """min_cara: cara mínima buscada en píxeles; por defecto, la variable de entorno LBP_MIN_CARA o MIN_CARA_DET (80). Más grande = más rápido (E41)."""
    cas = cargar_modelo(ruta); mc = min_cara or int(os.environ.get("LBP_MIN_CARA", MIN_CARA_DET))
    return lambda g: detectar(g, cas, tope, mc)


# ----------------------------------------------------------------- entrenamiento

def bajar_prioridad():
    """Prioridad baja (AGENTS.md: los experimentos pesados corren con nice). En Windows, «por debajo de lo normal»; los hijos la heredan."""
    cv2.setNumThreads(1)
    try: os.nice(10)
    except AttributeError:
        try:
            import ctypes; k = ctypes.windll.kernel32; k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
        except Exception: pass


def _recorte24(g, v):
    x, y, s = int(round(v[0])), int(round(v[1])), int(round(v[2])); H, W = g.shape
    if s < VENT or x < 0 or y < 0 or x + s > W or y + s > H: return None
    return cv2.resize(g[y:y + s, x:x + s], (VENT, VENT), interpolation=cv2.INTER_AREA)


def _muestras_iniciales(args):
    """Positivos (cara con margen y su espejo) y negativos al azar (IoU ≤ 0,1 con toda cara) de una imagen, a 800 px de ancho."""
    import hog_svm_cara as hs
    m, sem, n_neg = args; g, cajas, _ = hs.cargar_img(m)
    if g is None: return [], []
    rng = random.Random(sem); H, W = g.shape; vents = [hs.ventana_de_cara(c) for c in cajas]; pos, neg = [], []
    for c, v in zip(cajas, vents):
        if c[3] < hs.MIN_CARA * 0.8: continue
        r = _recorte24(g, v)
        if r is not None: pos += [r, r[:, ::-1].copy()]
    lmin = MIN_CARA * (1 + 2 * MARGEN); intentos = 0
    while len(neg) < n_neg and intentos < 60:
        intentos += 1; s = rng.uniform(lmin, max(lmin + 1, min(H, W) / 1.2)); v = (rng.uniform(0, max(1, W - s)), rng.uniform(0, max(1, H - s)), s, s)
        if any(_iou(v, w) > 0.1 for w in vents): continue
        r = _recorte24(g, v)
        if r is not None: neg.append(r)
    return pos, neg


def _minar(args):
    """Ventanas de una imagen que pasan TODAS las etapas actuales y no tocan ninguna cara (IoU ≤ 0,1): negativos difíciles. Devuelve
    (parches, ventanas revisadas, ventanas sin cara que pasan todas las etapas antes del tope por imagen)."""
    import hog_svm_cara as hs
    m, etapas, maximo, sem = args; g, cajas, _ = hs.cargar_img(m)
    if g is None: return [], 0, 0
    r = _ventanas(g)
    if r is None: return [], 0, 0
    vent, niv, imgs = r[3], r[4], r[5]; pas, _ = _puntuar_rapido(etapas, r); vents = [hs.ventana_de_cara(c) for c in cajas]
    idx = [i for i in np.where(pas == len(etapas))[0] if all(_iou((vent[i][0], vent[i][1], vent[i][2], vent[i][2]), w) <= 0.1 for w in vents)]
    random.Random(sem).shuffle(idx); out = []
    for i in idx[:maximo]:
        l, ox, oy = niv[i]; out.append(imgs[l][oy:oy + VENT, ox:ox + VENT].copy())
    return out, len(r[1]), len(idx)   # r[1] = base: una entrada por ventana revisada


def _histogramas(X, w, nP, bloque=400):
    """Suma de pesos por código (0–255) y por rasgo, para positivos (hp) y negativos (hn). X: (N, F) códigos uint8."""
    F = X.shape[1]; hp = np.zeros((F, 256)); hn = np.zeros((F, 256))
    for j0 in range(0, F, bloque):
        j1 = min(F, j0 + bloque); c = j1 - j0; off = (np.arange(c) * 256)[None, :]
        hp[j0:j1] = np.bincount((X[:nP, j0:j1].astype(np.int32) + off).ravel(), np.repeat(w[:nP], c), c * 256).reshape(c, 256)
        hn[j0:j1] = np.bincount((X[nP:, j0:j1].astype(np.int32) + off).ravel(), np.repeat(w[nP:], c), c * 256).reshape(c, 256)
    return hp, hn


def entrenar_etapa(XP, XN, geo, acierto_min, falsas_max, max_debiles, limite=None):
    """Una etapa: AdaBoost suave con tablas de 256 entradas (una por rasgo elegido) hasta que, con el umbral bajado para que el acierto sobre los
    positivos sea ≥ acierto_min, las falsas alarmas sean ≤ falsas_max. Devuelve la etapa, o None si se pasó el tiempo límite."""
    X = np.concatenate([XP, XN]); nP = len(XP); y = np.r_[np.ones(nP), -np.ones(len(XN))]
    w = np.where(y > 0, 0.5 / nP, 0.5 / len(XN)); s = np.zeros(len(X)); g_, l_ = [], []
    for t in range(max_debiles):
        if limite and time.time() > limite: return None
        hp, hn = _histogramas(X, w, nP); f = int(np.argmax(((hp - hn) ** 2 / (hp + hn + 1e-12)).sum(1)))
        lut = ((hp[f] - hn[f]) / (hp[f] + hn[f] + 1e-12)).astype(np.float32); h = lut[X[:, f]]
        s += h; w = w * np.exp(-y * h); w /= w.sum(); g_.append(geo[f]); l_.append(lut)
        sp = np.sort(s[:nP]); umbral = float(sp[int(np.floor((1 - acierto_min) * nP))])
        hit = float(np.mean(s[:nP] >= umbral)); fa = float(np.mean(s[nP:] >= umbral))
        if fa <= falsas_max: break
    return {"geo": np.array(g_, np.int32), "lut": np.array(l_, np.float32), "umbral": umbral - 1e-6, "acierto": hit, "falsas": fa}


def _codigos(parches, geo):
    iif, base, st = _integrales(parches)
    return np.stack([_codigo(iif, base, st, *g) for g in geo], 1) if len(parches) else np.zeros((0, len(geo)), np.uint8)


def _pasan(parches, etapas):
    if not etapas or not len(parches): return np.ones(len(parches), bool)
    iif, base, st = _integrales(parches); pas, _ = _puntuar(etapas, iif, base, st)
    return pas == len(etapas)


def entrenar(a):
    from concurrent.futures import ProcessPoolExecutor
    import joblib, hog_svm_cara as hs
    from rutas import exigir
    for d in ("datos/division_wider.csv", "datos/division_openimages.csv"): exigir(d, "Ver README.md / AGENTS.md.")
    bajar_prioridad(); t0 = time.time(); limite = t0 + a.horas_max * 3600; rng = np.random.default_rng(a.semilla)
    pos_img, min_img, resto = hs.partir_train()   # mismas imágenes que el HOG+SVM (semilla 1 de partir_train); «resto» no se usa
    imgs = pos_img + min_img; nombres_resto = {m["ruta"] for m in resto}
    assert not any(m["ruta"] in nombres_resto for m in imgs), "fuga: una imagen del «resto» entró al entrenamiento"
    print(f"imágenes: {len(imgs)} (partes 1 y 2 de partir_train; «resto» sin tocar: {len(resto)})", flush=True)
    todos = rasgos_mblbp(); modelo = {"version": 1, "ventana": VENT, "margen": MARGEN, "etapas": [], "parametros": vars(a), "semilla": a.semilla,
                                      "conteos": {"imagenes": len(imgs)}, "fecha": time.strftime("%Y-%m-%d %H:%M"), "cortado": False}
    with ProcessPoolExecutor(a.procesos, initializer=bajar_prioridad) as ex:
        r = list(ex.map(_muestras_iniciales, [(m, a.semilla * 100003 + i, a.neg_por_imagen) for i, m in enumerate(imgs)], chunksize=16))
        P = np.array([p for x, _ in r for p in x], np.uint8); N = np.array([n for _, x in r for n in x], np.uint8)
        if len(P) > a.max_positivos: P = P[rng.choice(len(P), a.max_positivos, replace=False)]
        modelo["conteos"].update(positivos=int(len(P)), negativos_iniciales=int(len(N)), rasgos_totales=int(len(todos)))
        print(f"positivos {len(P)} (con espejo), negativos al azar {len(N)}, rasgos MB-LBP {len(todos)} ({time.time() - t0:.0f} s)", flush=True)
        etapas = []
        for k in range(a.etapas):
            if time.time() > limite: modelo["cortado"] = True; print("tiempo máximo alcanzado antes de la etapa", k + 1, flush=True); break
            Pk = P[_pasan(P, etapas)]; need = 2 * len(Pk); N = N[_pasan(N, etapas)]
            if etapas and len(N) < need:   # minar negativos difíciles: ventanas sin cara que pasan todas las etapas actuales
                orden = rng.permutation(len(imgs)); revisadas = pasan = 0; nuevas = []
                for i0 in range(0, len(orden), 300):
                    if len(N) + len(nuevas) >= need or time.time() > limite: break
                    lote = [(imgs[j], etapas, a.minar_por_imagen, a.semilla * 7919 + k * 100003 + int(j)) for j in orden[i0:i0 + 300]]
                    for ps, nv, npas in ex.map(_minar, lote, chunksize=8): nuevas += ps; revisadas += nv; pasan += npas
                if nuevas: N = np.concatenate([N, np.array(nuevas, np.uint8)])
                print(f"  etapa {k + 1}: minados {len(nuevas)} negativos; {pasan} de {revisadas} ventanas sin cara pasan las {len(etapas)} etapas "
                      f"(tasa de falsas acumulada {pasan / max(1, revisadas):.2e})", flush=True)
            if len(N) < need:
                if time.time() > limite: modelo["cortado"] = True
                print(f"etapa {k + 1}: solo {len(N)} negativos de {need}; la cascada termina en {len(etapas)} etapas", flush=True); break
            Nk = N[rng.choice(len(N), need, replace=False)] if len(N) > need else N
            geo = todos[np.sort(rng.choice(len(todos), min(a.rasgos_por_etapa, len(todos)), replace=False))]
            et = entrenar_etapa(_codigos(Pk, geo), _codigos(Nk, geo), geo, a.acierto_min, a.falsas_max, a.max_debiles, limite)
            if et is None: modelo["cortado"] = True; print(f"tiempo máximo alcanzado durante la etapa {k + 1}: se descarta", flush=True); break
            etapas.append(et); N = Nk
            modelo.update(etapas=etapas, etapas_entrenadas=len(etapas)); os.makedirs(os.path.dirname(a.salida) or ".", exist_ok=True); joblib.dump(modelo, a.salida)
            print(f"etapa {k + 1}: {len(et['lut'])} débiles, acierto {et['acierto']:.4f}, falsas {et['falsas']:.3f}, positivos {len(Pk)}, negativos {len(Nk)} "
                  f"({time.time() - t0:.0f} s) — guardado", flush=True)
    modelo.update(etapas_entrenadas=len(etapas), segundos=round(time.time() - t0)); joblib.dump(modelo, a.salida)
    print(f"cascada: {len(etapas)} de {a.etapas} etapas{' (cortada por tiempo)' if modelo['cortado'] else ''}; {a.salida}", flush=True)


def _cli():
    for flujo in (sys.stdout, sys.stderr):   # en consolas de Windows sin UTF-8 (p. ej. cp932) los mensajes con tildes fallarían
        try: flujo.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError): pass
    ap = argparse.ArgumentParser(description="Cascada LBP propia (D21): entrenar o detectar.")
    sp = ap.add_subparsers(dest="orden", required=True)
    e = sp.add_parser("entrenar", help="entrena la cascada con partir_train() partes 1 y 2")
    e.add_argument("--semilla", type=int, default=1); e.add_argument("--etapas", type=int, default=20)
    e.add_argument("--acierto-min", type=float, default=0.995); e.add_argument("--falsas-max", type=float, default=0.5)
    e.add_argument("--max-debiles", type=int, default=100, help="tope de clasificadores débiles por etapa (opencv_traincascade: 100)")
    e.add_argument("--rasgos-por-etapa", type=int, default=3000, help="rasgos MB-LBP muestreados (con la semilla) en cada etapa, de 8.464")
    e.add_argument("--max-positivos", type=int, default=8000); e.add_argument("--neg-por-imagen", type=int, default=6)
    e.add_argument("--minar-por-imagen", type=int, default=20); e.add_argument("--horas-max", type=float, default=3.0)
    e.add_argument("--procesos", type=int, default=3); e.add_argument("--salida", default=RUTA_MODELO)
    d = sp.add_parser("detectar", help="detecta caras en una imagen y escribe una línea JSON")
    d.add_argument("--imagen", required=True); d.add_argument("--modelo", default=RUTA_MODELO); d.add_argument("--ancho", type=int, default=ANCHO)
    a = ap.parse_args()
    if a.orden == "entrenar": return entrenar(a)
    try: cas = cargar_modelo(a.modelo)
    except FileNotFoundError as err: print(err, file=sys.stderr); sys.exit(1)
    im = cv2.imread(a.imagen, cv2.IMREAD_GRAYSCALE) if os.path.exists(a.imagen) else None
    if im is None: print(f"No se pudo leer la imagen «{a.imagen}».", file=sys.stderr); sys.exit(2)
    H, W = im.shape; esc = min(1.0, a.ancho / W)
    g = cv2.resize(im, (int(W * esc), int(H * esc)), interpolation=cv2.INTER_AREA) if esc < 1 else im
    cajas = [{"x": int(c[0] / esc), "y": int(c[1] / esc), "ancho": int(c[2] / esc), "alto": int(c[3] / esc), "puntaje": round(p, 4)} for c, p in detectar(g, cas, TOPE, MIN_CARA_DET)]
    print(json.dumps({"imagen": a.imagen, "ancho": W, "alto": H, "cajas": cajas}, ensure_ascii=False))


if __name__ == "__main__":
    _cli()
