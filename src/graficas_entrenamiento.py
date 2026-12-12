"""E53: gráficas de entrenamiento y de validación de los modelos clásicos. No entrena nada: lee lo que ya quedó guardado.

  1. Detector combinado (segundo paso, HistGradientBoosting): pérdida logarítmica por árbol en entrenamiento y en la «validación interna»
     del boosting (15 % de los grupos de ENTRENAMIENTO apartado para la parada temprana; no es la división `val` del proyecto).
  2. Cascada LBP propia: por etapa, débiles, acierto y falsas de la etapa, y tasa de falsas acumulada medida al minar (borradores/e41-cascada.log).
  3. HOG+SVM propio: exactitud de entrenamiento y negativos por ronda de negativos difíciles (borradores/e41-base.log).
  4. Curva de umbral en `val` (804 WIDER + 1.549 Open Images): recall de la cara principal frente a falsos positivos por imagen, con las
     candidatas guardadas en el caché de E41 y el mismo conteo que `ablacion_fusion.py medir`. `test`, WIDER_val y FDDB no se tocan.

Uso (desde la raíz, con el entorno del proyecto, que tiene scikit-learn 1.9.1 como los modelos guardados; necesita matplotlib):
      python src/graficas_entrenamiento.py              # las cuatro (la 4 tarda unos minutos, 3 procesos de prioridad baja)
      python src/graficas_entrenamiento.py --sin-umbral # solo 1–3 (segundos)
Salida: borradores/figuras/e53-*.png y las cifras por pantalla (guardarlas en borradores/e53-bruto.log)."""
import argparse, os, re, sys, pickle, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODELOS = {"fusion_rapido": "modelos/fusion_rapido.pkl", "fusion_lbp_giros30": "modelos/fusion_lbp_giros30.pkl"}
CACHE_VAL = "datos/cache_fusion_e31_lbp80.pkl"   # E41: candidatas de las 14 fuentes (lbp_propia con cara mínima de 80 px), parte «validacion»
LOG_CASCADA = "borradores/e41-cascada.log"; LOG_HOGSVM = "borradores/e41-base.log"
SALIDA = "borradores/figuras"
UMBRALES = np.round(np.concatenate([np.arange(0.02, 0.10, 0.01), np.arange(0.10, 0.96, 0.025)]), 3)
NOMBRE_DS = {"wider": "WIDER", "openimages": "Open Images"}


def _plt():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
    return plt


# 1. Pérdida por árbol del segundo paso -----------------------------------------------------------------------------------------------
def grafica_perdida(plt):
    import joblib
    fig, ejes = plt.subplots(1, len(MODELOS), figsize=(6 * len(MODELOS), 4.2), sharey=True)
    for ax, (nombre, ruta) in zip(np.atleast_1d(ejes), MODELOS.items()):
        clf = joblib.load(ruta)["clf"]
        ent, val = -np.asarray(clf.train_score_), -np.asarray(clf.validation_score_)   # scoring «loss»: sklearn guarda la pérdida con signo menos
        mejor = int(np.argmin(val)); arboles = np.arange(len(ent))
        ax.plot(arboles, ent, label="entrenamiento"); ax.plot(arboles, val, label="validación interna (15 % de entrenamiento)")
        ax.axvline(mejor, color="gray", ls="--", lw=1); ax.annotate(f"mínimo: árbol {mejor}", (mejor, val[mejor]), textcoords="offset points", xytext=(6, 12), fontsize=8)
        ax.set_title(f"{nombre} ({clf.n_iter_} árboles, parada temprana)"); ax.set_xlabel("árboles (iteraciones del boosting)")
        print(f"[pérdida] {nombre}: árboles {clf.n_iter_}; pérdida inicial {ent[0]:.4f} / {val[0]:.4f}; final entrenamiento {ent[-1]:.4f}, "
              f"validación interna {val[-1]:.4f}; mínimo de validación interna {val[mejor]:.4f} en el árbol {mejor}; brecha final {val[-1] - ent[-1]:+.4f}")
    np.atleast_1d(ejes)[0].set_ylabel("pérdida logarítmica (menor es mejor)"); np.atleast_1d(ejes)[0].legend(fontsize=8)
    fig.suptitle("Segundo paso del detector combinado: pérdida por árbol", fontsize=11); fig.tight_layout()
    fig.savefig(f"{SALIDA}/e53-perdida-fusion.png"); plt.close(fig)


# 2. Cascada LBP por etapa ----------------------------------------------------------------------------------------------------------
def grafica_cascada(plt):
    txt = open(LOG_CASCADA, encoding="utf-8").read()
    et = [(int(a), int(b), float(c), float(d)) for a, b, c, d in re.findall(r"^etapa (\d+): (\d+) débiles, acierto ([\d.]+), falsas ([\d.]+)", txt, re.M)]
    acum = {int(a) - 1: float(b) for a, b in re.findall(r"etapa (\d+): minados .*?tasa de falsas acumulada ([\d.e+-]+)", txt)}   # medida tras las etapas 1..n
    n = np.array([e[0] for e in et]); deb = np.array([e[1] for e in et]); aci = np.array([e[2] for e in et]); fal = np.array([e[3] for e in et])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    a1.bar(n, deb, color="#8aa"); a1.set_xlabel("etapa"); a1.set_ylabel("clasificadores débiles"); a1.set_title("Tamaño de cada etapa")
    b = a1.twinx(); b.plot(n, aci, "o-", ms=3, label="acierto de la etapa (meta ≥ 0,995)"); b.plot(n, fal, "s-", ms=3, label="falsas de la etapa (meta ≤ 0,5)")
    b.set_ylim(0, 1.3); b.set_ylabel("tasa sobre los datos de la etapa"); b.legend(fontsize=8, loc="upper left", ncol=2, framealpha=0.95); b.grid(False)
    a1.set_ylim(0, deb.max() * 1.3); a1.set_xticks(n)
    xs = sorted(acum); a2.semilogy(xs, [acum[x] for x in xs], "o-", ms=3, label="falsas acumuladas, medidas al minar")
    a2.semilogy(n, np.cumprod(fal), "--", lw=1, label="producto de las falsas por etapa")
    a2.semilogy(n, np.cumprod(aci), ":", lw=1.5, label="acierto acumulado esperado (producto)")
    a2.set_xticks(n); a2.set_xlabel("etapas superadas"); a2.set_ylabel("tasa (escala log)"); a2.set_title("Rechazo de ventanas sin cara a lo largo de la cascada"); a2.legend(fontsize=8)
    fig.suptitle(f"Cascada LBP propia: {len(et)} etapas, {deb.sum()} débiles (entrenamiento; 4.500 imágenes de train)", fontsize=11); fig.tight_layout()
    fig.savefig(f"{SALIDA}/e53-cascada-etapas.png"); plt.close(fig)
    print(f"[cascada] {len(et)} etapas, {deb.sum()} débiles; acierto por etapa {aci.min():.4f}–{aci.max():.4f}; falsas por etapa {fal.min():.3f}–{fal.max():.3f}; "
          f"acierto acumulado esperado {np.prod(aci):.3f}; falsas acumuladas medidas tras {max(xs)} etapas: {acum[max(xs)]:.2e} (producto: {np.prod(fal):.2e})")


# 3. HOG+SVM por ronda de negativos difíciles ----------------------------------------------------------------------------------------
def grafica_hogsvm(plt):
    txt = open(LOG_HOGSVM, encoding="utf-8").read()
    r = [(int(a), int(b), int(c), float(d)) for a, b, c, d in re.findall(r"ronda (\d+): (\d+) positivos, (\d+) negativos; exactitud de entrenamiento ([\d.]+)", txt)]
    ron = [x[0] for x in r]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(ron, [x[2] for x in r], color="#bbb", label="negativos en el entrenamiento"); ax.set_xlabel("ronda de negativos difíciles"); ax.set_ylabel("negativos"); ax.set_xticks(ron)
    b = ax.twinx(); b.plot(ron, [x[3] for x in r], "o-", color="C3", label="exactitud de entrenamiento"); b.set_ylim(0.9, 1.0); b.set_ylabel("exactitud de entrenamiento"); b.grid(False)
    for x in r: b.annotate(f"{x[3]:.3f}", (x[0], x[3]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_title("HOG+SVM propio: rondas de negativos difíciles\n(baja la exactitud porque se agregan los negativos que confundía)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{SALIDA}/e53-hogsvm-rondas.png"); plt.close(fig)
    print("[hogsvm] " + "; ".join(f"ronda {a}: {b_} positivos, {c} negativos, exactitud {d:.3f}" for a, b_, c, d in r))


# 4. Curva de umbral en val ---------------------------------------------------------------------------------------------------------
_mod = {}

def _iniciar():
    import cascada_lbp, joblib
    cascada_lbp.bajar_prioridad()
    for k, ruta in MODELOS.items(): _mod[k] = joblib.load(ruta)

def _puntuar(d):
    """Para una imagen de val: probabilidad y caja de cada grupo, por modelo (como cargar_detector, pero con las candidatas del caché)."""
    import hog_svm_cara as hs, detector_fusion as df
    g, _, _ = hs.cargar_img({"ruta": d["ruta"], "cajas": []})
    if g is None: return None
    out = {"dataset": d["dataset"], "cajas": d["cajas"]}
    for k, m in _mod.items():
        c = [x for x in d["cands"] if x[1] in set(m["fuentes"])]
        if m.get("correccion"): c = df.corregir(c, m["correccion"])
        gr = df.agrupar(c, g, bool(m.get("extra")), tuple(m["orden_fuentes"])) if c else []
        p = m["clf"].predict_proba(np.array([f for _, f in gr]))[:, 1] if gr else np.zeros(0)
        out[k] = sorted(zip(p.tolist(), [cc for cc, _ in gr]), key=lambda t: -t[0])
    return out

def _contar(res, modelo, umbral):
    """Mismo conteo que ablacion_fusion.py medir: principal acertada (IoU ≥ 0,5), falsos positivos (sin contar cajas sobre caras < 48·0,8 px), tope de 3."""
    import hog_svm_cara as hs, detector_fusion as df
    r = {"wider": [0, 0, 0], "openimages": [0, 0, 0]}
    for d in res:
        cajas = d["cajas"]; pr = max(cajas, key=lambda c: c[3]); pred = [c for p, c in d[modelo] if p >= umbral][:df.MAX_CARAS]; usado = set(); fp = 0
        for c in pred:
            mejor = max(((hs.iou(c, g), k) for k, g in enumerate(cajas) if k not in usado), default=(0, None))
            if mejor[0] >= 0.5: usado.add(mejor[1]); continue
            if any(hs.iou(c, g) >= 0.3 for g in cajas if g[3] < 48 * 0.8): continue
            fp += 1
        r[d["dataset"]][0] += int(cajas.index(pr) in usado); r[d["dataset"]][1] += fp; r[d["dataset"]][2] += 1
    return {k: (a / n, f / n, n) for k, (a, f, n) in r.items()}

def grafica_umbral(plt, procesos):
    from concurrent.futures import ProcessPoolExecutor
    V = pickle.load(open(CACHE_VAL, "rb"))["validacion"]; t0 = time.time()
    print(f"[umbral] {len(V)} imágenes de val desde {CACHE_VAL}; {procesos} procesos de prioridad baja", flush=True)
    with ProcessPoolExecutor(procesos, initializer=_iniciar) as ex: res = [x for x in ex.map(_puntuar, V, chunksize=8) if x]
    print(f"[umbral] puntuadas {len(res)} imágenes en {time.time() - t0:.0f} s", flush=True)
    curvas = {m: [(u, _contar(res, m, u)) for u in UMBRALES] for m in MODELOS}
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, ds in zip(ejes, ("wider", "openimages")):
        n = curvas[next(iter(MODELOS))][0][1][ds][2]
        for i, m in enumerate(MODELOS):
            xs = [c[ds][1] for _, c in curvas[m]]; ys = [c[ds][0] for _, c in curvas[m]]; ax.plot(xs, ys, "-", color=f"C{i}", label=m)
            for umb, mk in ((0.1, "o"), (0.2, "s")):
                c = _contar(res, m, umb)[ds]; ax.plot(c[1], c[0], mk, color=f"C{i}", ms=7, mfc="white" if umb == 0.2 else f"C{i}")
                ax.annotate(f"{umb}", (c[1], c[0]), textcoords="offset points", xytext=(6, -10), fontsize=7, color=f"C{i}")
        ax.set_title(f"{NOMBRE_DS[ds]} (val, {n} imágenes)"); ax.set_xlabel("falsos positivos por imagen")
    ejes[0].set_ylabel("recall de la cara principal (IoU ≥ 0,5)"); ejes[0].legend(fontsize=8, title="● umbral 0,1 (app)   □ 0,2", title_fontsize=8)
    fig.suptitle("Detector combinado: recall de la cara principal frente a falsos positivos al mover el umbral (validación)", fontsize=11); fig.tight_layout()
    fig.savefig(f"{SALIDA}/e53-umbral-val.png"); plt.close(fig)
    for m in MODELOS:
        print(f"[umbral] {m}: umbral → WIDER recall / FP por imagen ; Open Images recall / FP por imagen")
        for u, c in curvas[m]:
            if u in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9) or np.isclose(u, [0.1, 0.2]).any():
                print(f"    {u:.3f}  {c['wider'][0]:.3f} / {c['wider'][1]:.2f} ; {c['openimages'][0]:.3f} / {c['openimages'][1]:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sin-umbral", action="store_true", help="no calcula la curva de umbral en val (la única que lee imágenes)")
    ap.add_argument("--procesos", type=int, default=3, help="procesos para la curva de umbral (AGENTS.md: no más de 3)")
    a = ap.parse_args()
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass
    os.makedirs(SALIDA, exist_ok=True); plt = _plt()
    grafica_perdida(plt); grafica_cascada(plt); grafica_hogsvm(plt)
    if not a.sin_umbral: grafica_umbral(plt, min(3, a.procesos))
    print(f"figuras en {SALIDA}/e53-*.png")
