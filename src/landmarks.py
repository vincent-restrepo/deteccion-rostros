"""Landmarks M2 (borradores/estrategia-landmarks.md): los 4 puntos básicos (centro de cada ojo, punta de la nariz, centro del labio inferior)
con rasgos clásicos (HOG, LBP) + regresor clásico (Ridge, k-NN, ExtraTrees). Solo visión clásica: nada de redes neuronales (regla nº 1).
Datos: Facial Keypoints (caras 96×96 en gris), división fija `datos/division_keypoints.csv` (no se regenera). Entrena con `train`,
mide en `val` y **nunca toca `test`**. Se compara contra el piso (forma media, NME 0,148, E23) y contra el detector Haar de ojos de OpenCV.
Los hiperparámetros se eligen solo con `train` (RidgeCV con validación cruzada generalizada; k y árboles fijos); `val` solo elige el método.
Comandos (desde la raíz del repo; con nice, los árboles usan 3 procesos):
  nice .venv/bin/python src/landmarks.py comparar [semilla=1] | tee borradores/e31-bruto.log
      → tabla de NME por método en val; el mejor queda en modelos/landmarks_m2.pkl (fuera de git) y el resumen en datos/landmarks_m2.txt
Como biblioteca (para M4):  from landmarks import cargar_modelo;  pred = cargar_modelo();  P = pred(gris96)  # (4, 2) en píxeles, orden BASICOS"""
import sys, os, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from keypoints_datos import cargar, indices, nme, BASICOS
RUTA_MODELO = "modelos/landmarks_m2.pkl"; RESUMEN = "datos/landmarks_m2.txt"; LADO = 96; TOLERANCIA = 0.10; PROCESOS = 3
OJO_IZQ, OJO_DER = 0, 1   # posiciones dentro de BASICOS; «left» es el ojo izquierdo de la persona (sale a la derecha de la imagen)

# ---------- rasgos ----------
HOG = lambda: cv2.HOGDescriptor((LADO, LADO), (16, 16), (8, 8), (8, 8), 9)   # bloques 16×16, celdas 8×8, 9 orientaciones → 4.356 valores

def rasgos_hog(X):
    h = HOG(); return np.array([h.compute(x).ravel() for x in X], np.float32)

def _tabla_uniforme():
    """LBP «uniforme»: los 58 códigos con ≤ 2 cambios 0↔1 en el círculo tienen su propia casilla; el resto va a la casilla 58."""
    t = np.full(256, 58, np.uint8); k = 0
    for c in range(256):
        b = [(c >> i) & 1 for i in range(8)]
        if sum(b[i] != b[(i + 1) % 8] for i in range(8)) <= 2: t[c] = k; k += 1
    return t
TABLA_LBP = _tabla_uniforme()
VECINOS = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))

def lbp(g):
    """Código LBP 3×3 de cada píxel interior (cada vecino ≥ centro pone un bit), pasado a las 59 casillas uniformes."""
    g = g.astype(np.int16); c = g[1:-1, 1:-1]; cod = np.zeros(c.shape, np.uint8); H, W = g.shape
    for i, (dy, dx) in enumerate(VECINOS): cod |= (g[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx] >= c).astype(np.uint8) << i
    return TABLA_LBP[cod]

def rasgos_lbp(X, celdas=6):
    """Histograma LBP uniforme por celda (6×6 celdas de 15 px) → 36 × 59 = 2.124 valores. Guarda dónde está cada textura."""
    out = []
    for x in X:
        u = lbp(x); n = u.shape[0] // celdas
        out.append(np.concatenate([np.bincount(u[i * n:(i + 1) * n, j * n:(j + 1) * n].ravel(), minlength=59) / (n * n)
                                   for i in range(celdas) for j in range(celdas)]))
    return np.array(out, np.float32)

RASGOS = {"hog": rasgos_hog, "lbp": rasgos_lbp, "hog+lbp": lambda X: np.hstack([rasgos_hog(X), rasgos_lbp(X)])}

# ---------- datos ----------
def datos(division, espejo=False):
    """Caras de `division` que tienen los 4 puntos básicos. X: (N, 96, 96) uint8; Y: (N, 4, 2) en píxeles.
    espejo=True agrega cada cara volteada en horizontal (x → 95 − x) e intercambia ojo izquierdo ↔ derecho (solo para entrenar)."""
    X, Y, nombres = cargar(); idx = indices(division); col = [nombres.index(b) for b in BASICOS]
    Xs, Ys = X[idx], Y[idx][:, col]; ok = ~np.isnan(Ys).any(axis=(1, 2)); Xs, Ys = Xs[ok], Ys[ok].astype(np.float64)
    if espejo:
        Ye = Ys.copy(); Ye[..., 0] = (LADO - 1) - Ye[..., 0]; Ye[:, [OJO_IZQ, OJO_DER]] = Ye[:, [OJO_DER, OJO_IZQ]]
        Xs, Ys = np.concatenate([Xs, Xs[:, :, ::-1]]), np.concatenate([Ys, Ye])
    return np.ascontiguousarray(Xs), Ys

# ---------- métodos ----------
def regresor(nombre, semilla):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    if nombre == "ridge":
        from sklearn.linear_model import RidgeCV   # alfa elegido con validación cruzada generalizada dentro de train
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13)))
    if nombre == "knn":
        from sklearn.neighbors import KNeighborsRegressor
        return make_pipeline(StandardScaler(), PCA(100, random_state=semilla), KNeighborsRegressor(10, weights="distance"))
    if nombre == "extratrees":
        from sklearn.ensemble import ExtraTreesRegressor
        return make_pipeline(StandardScaler(), PCA(100, random_state=semilla),
                             ExtraTreesRegressor(200, min_samples_leaf=2, n_jobs=PROCESOS, random_state=semilla))
    raise ValueError(nombre)

# (nombre en la tabla, rasgos, regresor, espejo al entrenar)
METODOS = [("Ridge · HOG", "hog", "ridge", False), ("Ridge · LBP", "lbp", "ridge", False), ("Ridge · HOG+LBP", "hog+lbp", "ridge", False),
           ("k-NN · HOG (PCA 100)", "hog", "knn", False), ("ExtraTrees · HOG (PCA 100)", "hog", "extratrees", False),
           ("Ridge · HOG + espejo", "hog", "ridge", True)]

def haar_ojos(Xv, media):
    """Línea base clásica sin entrenar: detector Haar de ojos de OpenCV (cascada clásica, no red). Si encuentra 2 ojos en la mitad de arriba
    usa sus centros; si no, la forma media. Nariz y boca siempre de la forma media (Haar no las da)."""
    cas = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml"); P = np.repeat(media[None], len(Xv), 0); con_dos = 0
    if cas.empty(): return None, 0   # opencv-python (requirements-clasico.txt) trae la cascada; otras instalaciones a veces no
    izq_a_la_derecha = media[OJO_IZQ, 0] > media[OJO_DER, 0]   # se mira en train, no se supone
    for i, x in enumerate(Xv):
        g = cv2.resize(x, (2 * LADO, 2 * LADO), interpolation=cv2.INTER_LINEAR)   # x2: los ojos de 96 px son muy chicos para la cascada
        ojos = [o for o in cas.detectMultiScale(g, 1.05, 3, minSize=(16, 16)) if o[1] + o[3] / 2 < 0.6 * 2 * LADO]
        ojos = sorted(ojos, key=lambda o: -o[2] * o[3])[:2]
        if len(ojos) < 2: continue
        c = sorted(((o[0] + o[2] / 2) / 2, (o[1] + o[3] / 2) / 2) for o in ojos)   # de izquierda a derecha de la imagen, en px de 96
        P[i, OJO_IZQ], P[i, OJO_DER] = (c[1], c[0]) if izq_a_la_derecha else (c[0], c[1]); con_dos += 1
    return P, con_dos

# ---------- medición ----------
def errores(P, V):
    """Error de cada punto dividido por la distancia entre ojos real de esa cara: (N, 4)."""
    return np.linalg.norm(P - V, axis=2) / np.linalg.norm(V[:, OJO_IZQ] - V[:, OJO_DER], axis=1)[:, None]

def intervalo_mejora(e_piso, e_mod, semilla, n=2000):
    """Bootstrap pareado (mismas caras) de la mejora de NME contra el piso: intervalo del 95 %."""
    rng = np.random.default_rng(semilla); d = e_piso.mean(1) - e_mod.mean(1)
    return np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)], [2.5, 97.5])

def fila(nombre, P, V, e_piso, semilla, seg):
    e = errores(P, V); lo, hi = intervalo_mejora(e_piso, e, semilla)
    por = " ".join(f"{v:.3f}" for v in e.mean(0))
    return (f"| {nombre} | {nme(P, V):.3f} | {e[:, :2].mean():.3f} | {por} | {(e.mean(1) < TOLERANCIA).mean():.3f} | "
            f"{lo:+.3f} a {hi:+.3f} | {seg * 1000:.1f} |"), nme(P, V), lo

def comparar(semilla=1):
    import joblib
    t0 = time.time(); Xt, Yt = datos("train"); Xte, Yte = datos("train", espejo=True); Xv, V = datos("val")
    print(f"caras con los 4 puntos: train {len(Xt)} (con espejo {len(Xte)}), val {len(Xv)}; semilla {semilla}", flush=True)
    media = Yt.mean(0); P0 = np.repeat(media[None], len(V), 0); e_piso = errores(P0, V)
    cab = ("| Método | NME 4 puntos | NME ojos | NME por punto (ojo izq, ojo der, nariz, labio inf.) | caras con error < 0,10 | "
           "mejora contra el piso (IC 95 %) | ms por cara |\n|---|---|---|---|---|---|---|")
    filas = [fila("Piso: forma media de train (E23)", P0, V, e_piso, semilla, 0)[0]]
    if abs(nme(P0, V) - 0.148) > 0.002: print(f"AVISO: el piso da {nme(P0, V):.3f} y E23 dio 0,148: revisa datos y división", flush=True)
    t = time.time(); Ph, con_dos = haar_ojos(Xv, media)
    if Ph is None: filas.append("| Haar de ojos | no disponible: falta haarcascade_eye.xml en esta instalación de OpenCV | | | | | |")
    else: filas.append(fila(f"Haar de ojos (2 ojos en {con_dos} de {len(Xv)}; resto forma media)", Ph, V, e_piso, semilla, (time.time() - t) / len(Xv))[0])
    print(cab + "\n" + "\n".join(filas), flush=True)
    cache = {}; mejor = None
    for nombre, ras, reg, espejo in METODOS:
        t = time.time(); Xa, Ya = (Xte, Yte) if espejo else (Xt, Yt)
        if (ras, espejo) not in cache: cache[(ras, espejo)] = RASGOS[ras](Xa)
        m = regresor(reg, semilla).fit(cache[(ras, espejo)], Ya.reshape(len(Ya), -1)); t_ent = time.time() - t
        t = time.time(); P = m.predict(RASGOS[ras](Xv)).reshape(-1, 4, 2); seg = (time.time() - t) / len(Xv)   # tiempo con rasgos incluidos
        linea, valor, lo = fila(nombre, P, V, e_piso, semilla, seg); filas.append(linea)
        extra = f" (alfa {m[-1].alpha_:g})" if reg == "ridge" else ""
        print(f"{linea}   entrenar {t_ent:.0f} s{extra}", flush=True)
        if mejor is None or valor < mejor[0]: mejor = (valor, nombre, ras, m, lo)
    valor, nombre, ras, m, lo = mejor; os.makedirs("modelos", exist_ok=True)
    joblib.dump({"metodo": nombre, "rasgos": ras, "modelo": m, "puntos": BASICOS, "lado": LADO, "semilla": semilla}, RUTA_MODELO)
    puerta = ("SÍ supera claramente el piso (el intervalo de la mejora no incluye 0)" if lo > 0 else
              "NO supera claramente el piso: según la estrategia, se para en M2 y se documenta")
    txt = (f"Landmarks M2 · 4 puntos básicos · medido en val (nunca test) · semilla {semilla}\n"
           f"caras: train {len(Xt)} (con espejo {len(Xte)}), val {len(Xv)}\n\n{cab}\n" + "\n".join(filas) +
           f"\n\nMejor en val: {nombre} (NME {valor:.3f}; piso {nme(P0, V):.3f}) → {puerta}. Guardado en {RUTA_MODELO}.\n"
           f"Nota: el mejor se eligió mirando val (optimismo pequeño, se compararon {len(METODOS)} métodos); test sin tocar.\n"
           f"Tiempo total: {time.time() - t0:.0f} s\n")
    print("\n" + txt); open(RESUMEN, "w", encoding="utf-8").write(txt)   # utf-8: en Windows el predeterminado (cp1252) no guarda «→»

def cargar_modelo(ruta=RUTA_MODELO):
    """Devuelve pred(gris96) → (4, 2) en píxeles de la cara 96×96 (orden BASICOS). La cara debe venir recortada y en gris, como en el dataset."""
    import joblib
    from rutas import exigir; exigir(ruta, "Primero: python src/landmarks.py comparar")
    d = joblib.load(ruta); f, m = RASGOS[d["rasgos"]], d["modelo"]
    def pred(g):
        g = cv2.resize(g, (LADO, LADO), interpolation=cv2.INTER_AREA) if g.shape != (LADO, LADO) else g
        return m.predict(f(g[None]))[0].reshape(4, 2)
    return pred

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "comparar": sys.exit(__doc__)
    comparar(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
