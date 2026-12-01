"""Landmarks M3 (borradores/estrategia-landmarks.md): los 15 puntos de Facial Keypoints, solo con visión clásica (regla nº 1: nada de redes).
Parte del mejor método de M2 (E31: Ridge sobre HOG+LBP) y compara:
  (1) un regresor por punto, cada uno entrenado con las caras que tienen ese punto (los 4 básicos están en ≈ 7.000 caras; los otros 11, en ≈ 2.200);
  (2) un solo regresor para los 15 puntos con las caras completas; (3) PCA sobre la forma (regresión de los coeficientes; la forma queda plausible);
  (4) el regresor por punto + 1 y 2 pasos de refinamiento local: HOG de un parche de 32×32 alrededor de cada punto → corrección de ese punto.
      Cada paso se entrena con las posiciones del paso anterior predichas dejando uno fuera, para no entrenar con posiciones demasiado buenas.
Ridge con el alfa elegido dejando uno fuera, en forma cerrada (lo mismo que hace RidgeCV por dentro); todo se elige con train.
Entrena con train, mide en val y **nunca toca test**. Puerta de M3: ser mejor que M2 en los 4 puntos básicos, sobre las mismas caras de val
(el intervalo del 95 % de la mejora no incluye 0). Cada cara de Facial Keypoints es un recorte de 96×96: no hay «tamaños de cara» que separar.
Comandos (desde la raíz del repo; tarda ≈ 10–20 min y usa ≈ 2 GB de memoria):
  .venv/bin/python src/landmarks_m3.py comparar [semilla=1]          Windows: .venv\\Scripts\\python src\\landmarks_m3.py comparar 1
      → tablas en pantalla y copia en borradores/e32-bruto.log; resumen en datos/landmarks_m3.txt; mejor modelo en modelos/landmarks_m3.pkl (fuera de git)
Modelo adoptado (D19, elegido después de ver val en E32): Ridge por punto + 1 paso de refinamiento. Para entrenarlo y guardarlo sin volver a elegir:
  .venv/bin/python src/landmarks_m3.py entrenar [semilla=1] [pasos=1]   → modelos/landmarks_m3.pkl; repite su medición en val solo como comprobación
Como biblioteca (para M4):  from landmarks_m3 import cargar_modelo;  pred = cargar_modelo();  P = pred(gris96)  # (15, 2) en píxeles, orden NOMBRES"""
import sys, os, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from keypoints_datos import cargar, indices, BASICOS
from landmarks import rasgos_hog, rasgos_lbp
RUTA_MODELO = "modelos/landmarks_m3.pkl"; RESUMEN = "datos/landmarks_m3.txt"; LOG = "borradores/e32-bruto.log"
LADO = 96; TOLERANCIA = 0.10; ALFAS = np.logspace(-1, 5, 13); VARIANZA_PCA = 0.95; MEDIO = 16   # parche de 2·MEDIO = 32 px
NME_M2 = 0.088   # E31: Ridge sobre HOG+LBP, 4 puntos básicos, val

_log = None
def anotar(txt=""):
    """Imprime y copia en el log crudo (en Windows no hay `tee`)."""
    print(txt, flush=True)
    if _log: _log.write(txt + "\n"); _log.flush()

def rasgos(X):   # los de M2 (E31): HOG + LBP uniforme
    return np.hstack([rasgos_hog(X), rasgos_lbp(X)])

# ---------- Ridge con «dejar uno fuera» en forma cerrada ----------
class RidgeLOO:
    """Ridge con columnas estandarizadas. Elige el alfa (de ALFAS) por error dejando uno fuera, calculado en forma cerrada con una sola
    descomposición: si hay más columnas que filas se descompone el núcleo X·Xᵀ; si no, Xᵀ·X. Guarda en `loo` las predicciones de train
    dejando uno fuera (cada fila predicha por un modelo que no la vio): con ellas se entrena el paso siguiente sin optimismo."""
    def fit(self, X, Y):
        X = np.asarray(X, np.float32); Y = np.asarray(Y, np.float64); n, p = X.shape
        self.mx = X.mean(0); self.sx = X.std(0) + 1e-6; Xs = (X - self.mx) / self.sx; self.my = Y.mean(0); Yc = Y - self.my
        if p >= n:   # núcleo: Ŷ = U·diag(s/(s+a))·Uᵀ·Y
            s, U = np.linalg.eigh((Xs @ Xs.T).astype(np.float64)); s = np.clip(s, 0, None); B = U.T @ Yc; Z, g = U, lambda a: s / (s + a)
        else:        # primal: Ŷ = Z·diag(1/(s+a))·Zᵀ·Y, con Z = X·V
            s, V = np.linalg.eigh((Xs.T @ Xs).astype(np.float64)); s = np.clip(s, 0, None); Z = Xs.astype(np.float64) @ V; B = Z.T @ Yc
            g = lambda a: 1.0 / (s + a)
        Z2 = Z ** 2; mejor = None
        for a in ALFAS:
            f = g(a); Yhat = Z @ (f[:, None] * B); h = Z2 @ f + 1.0 / n   # + 1/n: el intercepto (se centró Y)
            loo = Yc - (Yc - Yhat) / (1 - h)[:, None]; err = float(np.mean((loo - Yc) ** 2))
            if mejor is None or err < mejor[0]: mejor = (err, a, loo)
        _, self.alfa, loo = mejor; f = g(self.alfa)
        self.W = (Xs.T.astype(np.float64) @ (U @ (B / (s + self.alfa)[:, None]))) if p >= n else (V @ (f[:, None] * B))
        self.W = self.W.astype(np.float32); self.loo = loo + self.my
        return self
    def predict(self, X): return ((np.asarray(X, np.float32) - self.mx) / self.sx) @ self.W + self.my
    def ligero(self): self.loo = None; return self   # para guardar sin las predicciones de train

# ---------- parches para el refinamiento ----------
HOG_PARCHE = lambda: cv2.HOGDescriptor((2 * MEDIO, 2 * MEDIO), (16, 16), (8, 8), (8, 8), 9)   # 324 valores

def con_borde(X): return np.pad(X, ((0, 0), (MEDIO, MEDIO), (MEDIO, MEDIO)), mode="edge")

def rasgos_parches(Xb, P):
    """HOG del parche de 32×32 centrado en P[i] (px de la cara de 96) en la imagen con borde Xb[i]."""
    h = HOG_PARCHE(); out = np.empty((len(P), 324), np.float32)
    for i, (x, y) in enumerate(P):
        cx, cy = int(round(np.clip(x, 0, LADO - 1))) + MEDIO, int(round(np.clip(y, 0, LADO - 1))) + MEDIO
        out[i] = h.compute(np.ascontiguousarray(Xb[i, cy - MEDIO:cy + MEDIO, cx - MEDIO:cx + MEDIO])).ravel()
    return out

# ---------- métodos ----------
def por_punto(F, Y):
    """Un Ridge por punto, con las filas que tienen ese punto. Devuelve los modelos y las predicciones honestas (dejando uno fuera) de train."""
    modelos, honestas = [], np.full(Y.shape, np.nan)
    for k in range(Y.shape[1]):
        ok = ~np.isnan(Y[:, k]).any(1); m = RidgeLOO().fit(F[ok], Y[ok, k]); honestas[ok, k] = m.loo; modelos.append(m.ligero())
        anotar(f"   punto {k + 1:2d}/{Y.shape[1]}: {int(ok.sum())} caras de train, alfa {m.alfa:g}")
    return modelos, honestas

def refinar(Xb, Y, P_honestas):
    """Un paso de refinamiento: por punto, HOG del parche en la posición actual → corrección (verdad − posición)."""
    modelos, nuevas = [], np.full(Y.shape, np.nan)
    for k in range(Y.shape[1]):
        ok = ~np.isnan(Y[:, k]).any(1) & ~np.isnan(P_honestas[:, k]).any(1)
        Fp = rasgos_parches(Xb[ok], P_honestas[ok, k]); m = RidgeLOO().fit(Fp, Y[ok, k] - P_honestas[ok, k])
        nuevas[ok, k] = P_honestas[ok, k] + m.loo; modelos.append(m.ligero())
    return modelos, nuevas

def aplicar_refinamiento(modelos, Xb, P):
    P = P.copy()
    for k, m in enumerate(modelos): P[:, k] = P[:, k] + m.predict(rasgos_parches(Xb, P[:, k]))
    return P

def predecir_modelo(d, F, Xb):
    """Predicción (N, 15, 2) de un modelo guardado por este script, a partir de los rasgos F (HOG+LBP) y las imágenes con borde Xb."""
    if d["tipo"] == "conjunto": return d["modelo"].predict(F).reshape(len(F), -1, 2)
    if d["tipo"] == "pca": return (d["modelo"].predict(F) @ d["componentes"] + d["media"]).reshape(len(F), -1, 2)
    P = np.stack([m.predict(F) for m in d["puntos"]], 1)
    for paso in d["pasos"]: P = aplicar_refinamiento(paso, Xb, P)
    return P

# ---------- medición ----------
def errores(P, Y, ojos):
    """Error de cada punto / distancia entre ojos real de la cara: (N, 15), NaN donde falta el punto."""
    return np.linalg.norm(P - Y, axis=2) / np.linalg.norm(Y[:, ojos[0]] - Y[:, ojos[1]], axis=1)[:, None]

def intervalo(a, b, semilla, n=2000):
    """Bootstrap pareado (mismas caras) de mean(a − b): intervalo del 95 %."""
    rng = np.random.default_rng(semilla); d = a - b
    return np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)], [2.5, 97.5])

def comparar(semilla=1):
    global _log
    import joblib
    os.makedirs("borradores", exist_ok=True); _log = open(LOG, "w", encoding="utf-8"); t0 = time.time()
    X, Y, nombres = cargar(); tr, va = indices("train"), indices("val")
    ojos = (nombres.index("left_eye_center"), nombres.index("right_eye_center")); bas = [nombres.index(b) for b in BASICOS]
    Xt, Yt, Xv, Yv = X[tr], Y[tr].astype(np.float64), X[va], Y[va].astype(np.float64)
    completas_t = ~np.isnan(Yt).any((1, 2)); completas_v = ~np.isnan(Yv).any((1, 2)); bas_v = ~np.isnan(Yv[:, bas]).any((1, 2))
    anotar(f"Landmarks M3 · 15 puntos · semilla {semilla} · train {len(tr)} caras ({int(completas_t.sum())} con los 15 puntos) · "
           f"val {len(va)} ({int(completas_v.sum())} con los 15; {int(bas_v.sum())} con los 4 básicos) · test sin tocar")
    t = time.time(); Ft = rasgos(Xt); tf = time.time(); Fv = rasgos(Xv); seg_rasgos = (time.time() - tf) / len(Xv)
    Xbt, Xbv = con_borde(Xt), con_borde(Xv); anotar(f"rasgos HOG+LBP: {Ft.shape[1]} valores por cara ({time.time() - t:.0f} s)")
    res = {}   # nombre → (P_val, modelo para guardar, segundos por cara sin rasgos)

    # Piso: la forma media de train, punto por punto (cada punto con las caras que lo tienen)
    res["Piso: forma media"] = (np.repeat(np.nanmean(Yt, 0)[None], len(va), 0), None, 0.0)
    # Referencia M2 (E31): Ridge sobre HOG+LBP con las caras que tienen los 4 básicos; solo predice esos 4
    anotar("M2 de referencia (4 básicos)…"); t = time.time(); ok = ~np.isnan(Yt[:, bas]).any((1, 2))
    m2 = RidgeLOO().fit(Ft[ok], Yt[ok][:, bas].reshape(int(ok.sum()), -1)); tp = time.time()
    P = np.full(Yv.shape, np.nan); P[:, bas] = m2.predict(Fv).reshape(len(va), 4, 2)
    res["M2: Ridge · HOG+LBP, 4 puntos (E31)"] = (P, None, (time.time() - tp) / len(va)); anotar(f"   alfa {m2.alfa:g} ({time.time() - t:.0f} s)")
    # (1) Un Ridge por punto
    anotar("(1) Ridge por punto…"); t = time.time(); mod_pp, hon = por_punto(Ft, Yt); tp = time.time()
    P1 = np.stack([m.predict(Fv) for m in mod_pp], 1); s1 = (time.time() - tp) / len(va)
    res["Ridge por punto"] = (P1, {"tipo": "por_punto", "puntos": mod_pp, "pasos": []}, s1); anotar(f"   ({time.time() - t:.0f} s)")
    # (2) Un solo Ridge con las caras completas
    anotar("(2) Ridge con las caras completas…"); t = time.time()
    mc = RidgeLOO().fit(Ft[completas_t], Yt[completas_t].reshape(int(completas_t.sum()), -1)); tp = time.time()
    res["Ridge, solo caras completas"] = (mc.predict(Fv).reshape(len(va), -1, 2), {"tipo": "conjunto", "modelo": mc.ligero()}, (time.time() - tp) / len(va))
    anotar(f"   alfa {mc.alfa:g} ({time.time() - t:.0f} s)")
    # (3) PCA de la forma (caras completas): k = menor número de componentes con ≥ 95 % de la varianza en train
    anotar("(3) PCA de la forma…"); t = time.time(); S = Yt[completas_t].reshape(int(completas_t.sum()), -1); media = S.mean(0)
    _, sv, Vt = np.linalg.svd(S - media, full_matrices=False); var = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    k = int(np.searchsorted(var, VARIANZA_PCA) + 1); comp = Vt[:k]; mp = RidgeLOO().fit(Ft[completas_t], (S - media) @ comp.T); tp = time.time()
    res[f"PCA de la forma ({k} componentes)"] = ((mp.predict(Fv) @ comp + media).reshape(len(va), -1, 2),
                                                {"tipo": "pca", "modelo": mp.ligero(), "componentes": comp, "media": media}, (time.time() - tp) / len(va))
    anotar(f"   {k} componentes ({100 * var[k - 1]:.1f} % de la varianza), alfa {mp.alfa:g} ({time.time() - t:.0f} s)")
    # (4) Ridge por punto + refinamiento local (1 y 2 pasos), entrenado con posiciones honestas
    P, pasos = P1, []
    for n_paso in (1, 2):
        anotar(f"(4) refinamiento, paso {n_paso}…"); t = time.time(); mod_r, hon = refinar(Xbt, Yt, hon); pasos.append(mod_r); tp = time.time()
        P = aplicar_refinamiento(mod_r, Xbv, P); s1 += (time.time() - tp) / len(va)
        res[f"Ridge por punto + {n_paso} paso{'s' if n_paso > 1 else ''} de refinamiento"] = (P, {"tipo": "por_punto", "puntos": mod_pp, "pasos": list(pasos)}, s1)
        anotar(f"   ({time.time() - t:.0f} s)")

    # ---------- tablas ----------
    ref = errores(res["M2: Ridge · HOG+LBP, 4 puntos (E31)"][0], Yv, ojos)[bas_v][:, bas].mean(1)
    if abs(ref.mean() - NME_M2) > 0.003: anotar(f"AVISO: la referencia M2 da {ref.mean():.3f} y E31 dio {NME_M2}: revisa datos y versiones")
    cab = (f"| Método | NME 15 puntos ({int(completas_v.sum())} caras completas) | NME 4 básicos ({int(bas_v.sum())} caras) | "
           f"mejora en los 4 básicos contra M2 (IC 95 %) | caras completas con error < 0,10 | RMSE px | ms por cara |\n|---|---|---|---|---|---|---|")
    filas, por_pt, mejor = [], {}, None
    for nombre, (P, mod, seg) in res.items():
        e = errores(P, Yv, ojos); e4 = e[bas_v][:, bas].mean(1); lo, hi = intervalo(ref, e4, semilla); por_pt[nombre] = np.array([np.nanmean(c) if (~np.isnan(c)).any() else np.nan for c in e.T])
        if np.isnan(P[0]).any():   # solo predice los 4 básicos
            n15, dentro, rmse = "—", "—", "—"
        else:
            e15 = e[completas_v].mean(1); n15 = f"{e15.mean():.3f}"; dentro = f"{(e15 < TOLERANCIA).mean():.3f}"
            rmse = f"{np.sqrt(np.nanmean((P - Yv) ** 2)):.2f}"
            if mod is not None and (mejor is None or e15.mean() < mejor[0]): mejor = (e15.mean(), nombre, mod, e4.mean(), lo, hi)
        mejora = "—" if nombre.startswith("M2") else f"{lo:+.3f} a {hi:+.3f}"
        filas.append(f"| {nombre} | {n15} | {e4.mean():.3f} | {mejora} | {dentro} | {rmse} | {(seg + seg_rasgos) * 1000 if mod or nombre.startswith('M2') else 0:.1f} |")
    cortos = list(res)
    tabla_pt = ("| Punto | caras en val | " + " | ".join(cortos) + " |\n|---|---|" + "---|" * len(cortos) + "\n" +
                "\n".join(f"| {nombres[k]} | {int((~np.isnan(Yv[:, k]).any(1)).sum())} | " +
                          " | ".join("—" if np.isnan(por_pt[c][k]) else f"{por_pt[c][k]:.3f}" for c in cortos) + " |" for k in range(len(nombres))))
    n15, nombre, mod, n4, lo, hi = mejor
    puerta = (f"SÍ: mejor que M2 en los 4 básicos ({n4:.3f} contra {ref.mean():.3f}; el intervalo de la mejora, {lo:+.3f} a {hi:+.3f}, no incluye 0)" if lo > 0 else
              f"NO: en los 4 básicos da {n4:.3f} contra {ref.mean():.3f} de M2 (intervalo de la mejora {lo:+.3f} a {hi:+.3f}); según la estrategia, se para en M3 y se documenta")
    os.makedirs("modelos", exist_ok=True)
    joblib.dump({**mod, "metodo": nombre, "nombres": nombres, "lado": LADO, "semilla": semilla}, RUTA_MODELO)
    txt = (f"Landmarks M3 · 15 puntos · medido en val (nunca test) · semilla {semilla}\n"
           f"train {len(tr)} caras ({int(completas_t.sum())} completas); val {len(va)} ({int(completas_v.sum())} completas, {int(bas_v.sum())} con los 4 básicos)\n\n"
           f"{cab}\n" + "\n".join(filas) + f"\n\nNME por punto (cada punto sobre las caras de val que lo tienen):\n\n{tabla_pt}\n\n"
           f"Mejor en val (por NME de los 15 puntos): {nombre} (NME {n15:.3f}). Puerta de M3: {puerta}. Guardado en {RUTA_MODELO}.\n"
           f"Nota: el mejor se eligió mirando val (se compararon {len(res) - 2} métodos: optimismo pequeño); test sin tocar.\n"
           f"Tiempo total: {time.time() - t0:.0f} s\n")
    anotar("\n" + txt); open(RESUMEN, "w", encoding="utf-8").write(txt); _log.close()

def cargar_modelo(ruta=RUTA_MODELO):
    """Devuelve pred(gris96) → (15, 2) en píxeles de la cara 96×96 (orden de los nombres del dataset). La cara va recortada y en gris."""
    import joblib
    from rutas import exigir; exigir(ruta, "Primero: python src/landmarks_m3.py comparar")
    d = joblib.load(ruta)
    def pred(g):
        g = cv2.resize(g, (LADO, LADO), interpolation=cv2.INTER_AREA) if g.shape != (LADO, LADO) else g
        return predecir_modelo(d, rasgos(g[None]), con_borde(g[None]))[0]
    return pred

def entrenar(semilla=1, pasos=1):
    """D19: entrena solo el método adoptado (Ridge por punto + `pasos` pasos de refinamiento) con train y lo guarda. No elige nada:
    la medición en val se repite solo para comprobar que reproduce E32 (con 1 paso: 0,042 en los 15 puntos y 0,082 en los 4 básicos)."""
    import joblib
    t0 = time.time(); X, Y, nombres = cargar(); tr, va = indices("train"), indices("val")
    ojos = (nombres.index("left_eye_center"), nombres.index("right_eye_center")); bas = [nombres.index(b) for b in BASICOS]
    Xt, Yt, Xv, Yv = X[tr], Y[tr].astype(np.float64), X[va], Y[va].astype(np.float64)
    anotar(f"Entrenando el modelo de D19: Ridge por punto + {pasos} paso(s) de refinamiento · semilla {semilla} · train {len(tr)} caras")
    Ft, Fv, Xbt, Xbv = rasgos(Xt), rasgos(Xv), con_borde(Xt), con_borde(Xv)
    mod_pp, hon = por_punto(Ft, Yt); P = np.stack([m.predict(Fv) for m in mod_pp], 1); lista = []
    for n_paso in range(1, pasos + 1):
        anotar(f"refinamiento, paso {n_paso}…"); mod_r, hon = refinar(Xbt, Yt, hon); lista.append(mod_r); P = aplicar_refinamiento(mod_r, Xbv, P)
    nombre = f"Ridge por punto + {pasos} paso{'s' if pasos > 1 else ''} de refinamiento (D19)"; os.makedirs("modelos", exist_ok=True)
    joblib.dump({"tipo": "por_punto", "puntos": mod_pp, "pasos": lista, "metodo": nombre, "nombres": nombres, "lado": LADO, "semilla": semilla}, RUTA_MODELO)
    e = errores(P, Yv, ojos); comp = ~np.isnan(Yv).any((1, 2)); b = ~np.isnan(Yv[:, bas]).any((1, 2))
    anotar(f"Guardado {RUTA_MODELO}: {nombre}. Comprobación en val (no se elige nada): NME 15 puntos {e[comp].mean():.3f} ({int(comp.sum())} caras), "
           f"NME 4 básicos {e[b][:, bas].mean():.3f} ({int(b.sum())} caras); E32 dio 0,042 y 0,082 con 1 paso. {time.time() - t0:.0f} s")

if __name__ == "__main__":
    import landmarks_m3 as mod   # así el modelo se guarda como landmarks_m3.RidgeLOO (con __main__ no se podría cargar desde otro script)
    ordenes = {"comparar": mod.comparar, "entrenar": mod.entrenar}
    if len(sys.argv) < 2 or sys.argv[1] not in ordenes: sys.exit(__doc__)
    ordenes[sys.argv[1]](*[int(a) for a in sys.argv[2:]])
