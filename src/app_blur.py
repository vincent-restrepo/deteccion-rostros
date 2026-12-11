"""Interfaz local: video a la izquierda, panel de casillas a la derecha. Solo caras: detector combinado de la cara principal (E15) si están los modelos, y Haar con cabezas inclinadas y perfiles como apoyo.
Uso:  .venv/bin/python src/app_blur.py [--fuente 0|archivo.mp4|foto.jpg] [--puerto 8765] [--registro-calidad ARCHIVO] [--sin-calidad]
Abre http://localhost:8765. Sin dependencias extra: servidor http.server + video MJPEG.
Las capturas se guardan en salidas_demo/ (solo local, fuera de git).
Calidad (D23): la nitidez y el brillo de cada cara se miden en el hilo de detección y se muestran en el panel; solo se escribe un CSV
con --registro-calidad (sugerido: salidas_demo/calidad.csv). --sin-calidad lo apaga todo."""
import argparse, atexit, json, os, threading, time, collections
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys
import cv2
import numpy as np
cv2.setNumThreads(3)   # HILOS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detector_caras import Detector, _nms
from ediciones import editar
import reconocer_transformacion as RT
import comprobar_metadatos as CM
import calidad

REVISOR_EXPERIMENTAL = False
CALIDAD = True              # D23: medir nitidez y brillo de cada cara en el hilo de detección (--sin-calidad lo apaga)
REGISTRO = None             # calidad.Registro si se arrancó con --registro-calidad; si no, no se escribe ningún archivo (aclaración 2)

# --- parámetros (privacidad: falso negativo peor que falso positivo, D2) ---
VENTANA, MIN_VOTOS = 4, 1   # en DETECCIONES (≈2,5 por segundo): se esconde desde la primera vez que se ve (falso negativo peor, D2)
RETENER = 4                 # detecciones (≈1,6 s) que se sigue escondiendo una cara tras perderla
MARGEN_OVALO = 0.25         # desenfoque, tapado y ruido (óvalo): se agranda la caja un 25 % para cubrir frente y mentón. Con 0,20 el 74–85 % de las caras quedaban cubiertas al 95 %, contra 87–93 % con 0,25 (E38, D20)
MARGEN_RECT = 0.10          # pixelado (rectángulo): con 0,10 se cubre 0,97–0,98 de la cara y se tapa ≈ 35 % menos área que con 0,25 (E38, D20)
ALFA_DET = 1.0              # peso de la detección al actualizar una pista (antes 0,5: mezclaba con una caja vieja y desfasada); el suavizado ahora lo hace CajasVivas (E39)
BETA = 0.3                  # al llegar una detección, el objetivo mezcla la caja que ya se sigue (peso 1 − BETA) con la detección (peso BETA); la detección es de ≈ 0,3 s antes (E39)
K_ACERCAR = 0.3             # fracción de la distancia que la caja mostrada avanza hacia el objetivo en cada cuadro: no salta (E39)
ESCALA_LK = True            # el flujo óptico también sigue el cambio de tamaño de la cara (acercarse o alejarse), no solo el desplazamiento (E39)
ANCHO_DET = 960             # frontal y perfil se buscan a este ancho; a 480 se perdían las caras del fondo (E8)
ANCHO_GIROS = 480           # los giros (lo más caro) se prueban solo a este ancho: las cabezas inclinadas cercanas son grandes
FPS_MAX = 20                # tope de cuadros por segundo del video mostrado
HILOS = 3                   # hilos que puede usar OpenCV (para no calentar el equipo)
ANCHO_FUSION = 640          # ancho de trabajo del detector combinado: a 640 px la cara principal se encuentra igual que a 800 y tarda un 37 % menos (E20)
FRONTAL_FUSION = None       # función de detección frontal del detector combinado, o None para usar Haar (se decide al arrancar)
INTERVALO = 0.4             # segundos mínimos entre detecciones (≈ 2,5 por segundo): cada una cuesta ≈ 0,3 s de procesador (E8)

ESTADO = {"esconder": True, "modo": "desenfoque", "bloque": 16, "fuerza": 1.0, "color": "negro", "ruido": 80,
          "n_caras": 0, "fps": 0.0, "det_ms": 0, "fuente": "", "error": "", "calidad": [], "calidad_activa": True}
LOCK = threading.Lock()
ULTIMO_JPG = None
ULTIMO_T = 0.0          # hora del último cuadro bueno de la cámara; sirve para avisar «Por favor activar cámara»
SIN_CAMARA_S = 2.0      # segundos sin cuadros nuevos para considerar la cámara apagada
ULTIMO_FRAME = None
ULTIMO_CRUDO = None; N_CRUDO = 0; CAJAS = []; VCAJAS = 0
ULTIMA_CAPTURA = None; RECONOCIDA = None   # ruta de la última captura y su versión con contornos rojos (jpg en memoria)


class Pista:
    def __init__(self, caja):
        self.caja = np.array(caja, float); self.votos = collections.deque([1], maxlen=VENTANA)
        self.sin_ver = 0; self.confirmada = False

    def centro(self):
        x, y, w, h = self.caja; return x + w / 2, y + h / 2


class Seguimiento:
    """Une detecciones con pistas por cercanía y suaviza con votación en ventana."""
    def __init__(self, alfa=None): self.pistas = []; self.alfa = ALFA_DET if alfa is None else alfa

    def actualizar(self, dets):
        usadas = set()
        for p in self.pistas:
            mejor, md = None, 1e9
            cx, cy = p.centro()
            for j, d in enumerate(dets):
                if j in usadas: continue
                dx, dy = d[0] + d[2] / 2 - cx, d[1] + d[3] / 2 - cy
                dist = (dx * dx + dy * dy) ** 0.5
                if dist < md and dist < max(p.caja[2], p.caja[3]) * 0.8: mejor, md = j, dist
            if mejor is None:
                p.votos.append(0); p.sin_ver += 1
            else:
                usadas.add(mejor); p.votos.append(1); p.sin_ver = 0
                p.caja = (1 - self.alfa) * p.caja + self.alfa * np.array(dets[mejor], float)   # con alfa = 1 la pista toma la detección; el suavizado va en CajasVivas
            if sum(p.votos) >= MIN_VOTOS: p.confirmada = True
        for j, d in enumerate(dets):
            if j not in usadas:
                nueva = Pista(d); nueva.confirmada = sum(nueva.votos) >= MIN_VOTOS; self.pistas.append(nueva)
        self.pistas = [p for p in self.pistas if (p.confirmada and p.sin_ver <= RETENER) or (not p.confirmada and p.sin_ver <= VENTANA)]
        return [p for p in self.pistas if p.confirmada]


def unir(cajas, umbral=0.3):
    """Cajas que se solapan mucho (dos pistas de la misma cara) se unen en una: así no se esconde dos veces el mismo lugar."""
    cajas = [list(c) for c in cajas]; cambio = True
    while cambio:
        cambio = False
        for i in range(len(cajas)):
            for j in range(i + 1, len(cajas)):
                a, b = cajas[i], cajas[j]
                ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
                inter = ix * iy
                if inter and inter / min(a[2] * a[3], b[2] * b[3]) >= umbral + 0.2:
                    x0, y0 = min(a[0], b[0]), min(a[1], b[1]); x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                    cajas[i] = [x0, y0, x1 - x0, y1 - y0]; del cajas[j]; cambio = True; break
            if cambio: break
    return [tuple(c) for c in cajas]


def aplicar(img, cajas, modo, bloque=16, fuerza=1.0, color="negro", ruido=80):
    forma = "rect" if modo in ("pixelado", "mosaico") else "ovalo"   # D7/D10/D23: desenfoque, tapado y ruido van en óvalo; pixelado y mosaico, en rectángulo (sus bloques son cuadros)
    margen = MARGEN_RECT if forma == "rect" else MARGEN_OVALO   # D20
    for caja in unir(cajas):
        editar(img, caja, modo, margen, bloque, fuerza, color, forma, ruido)


def lista_calidad(pistas, gris):
    """Calidad de las caras de esta vuelta (D23): solo pistas confirmadas y vistas ahora (aclaraciones 3 y 5), unidas como en
    aplicar() (aclaración 6), medidas sobre el gris del cuadro crudo (sin la cara escondida). Cajas en enteros."""
    cajas = unir([tuple(p.caja) for p in pistas if p.confirmada and p.sin_ver == 0])
    return calidad.medir_caras(gris, [tuple(int(round(v)) for v in c) for c in cajas])


def publicar_vuelta(vuelta, cal):
    """Deja la medición en ESTADO (con el candado) y, si hay registro, agrega las filas (sin el candado: el disco no frena a nadie)."""
    with LOCK: ESTADO["calidad"] = cal
    if REGISTRO is not None and cal:
        REGISTRO.agregar([{"origen": "app", "id": vuelta, "cara": i, "x": c["caja"][0], "y": c["caja"][1], "w": c["caja"][2], "h": c["caja"][3],
                           "alto_cara": c["alto_cara"], "nitidez": c["nitidez"], "brillo": c["brillo"]} for i, c in enumerate(cal)])


def hilo_deteccion():
    """Detecta en segundo plano con el último cuadro; el video sigue fluido y usa las últimas cajas confirmadas."""
    global CAJAS, VCAJAS
    alta = Detector(giros=False, perfil=False); perfil = Detector(giros=False, frontal=False); giros = Detector(perfil=False); seg = Seguimiento(); vistos = -1; vuelta = 0
    while True:
        with LOCK: frame, num = ULTIMO_CRUDO, N_CRUDO
        if frame is None or num == vistos: time.sleep(0.01); continue
        vistos = num; t = time.time(); vuelta += 1
        H, W = frame.shape[:2]; esc = min(1.0, ANCHO_DET / W)
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g1 = cv2.resize(gris, (int(W * esc), int(H * esc)), interpolation=cv2.INTER_AREA)
        if FRONTAL_FUSION is not None:                                          # detector combinado (E15): cara principal, hasta 3 cajas
            ef = min(1.0, ANCHO_FUSION / W); gf = cv2.resize(gris, (int(W * ef), int(H * ef)), interpolation=cv2.INTER_AREA)
            items = [(tuple(int(v / ef) for v in c), 0) for c in FRONTAL_FUSION(gf)]
        else: items = [(tuple(int(v / esc) for v in c), 0) for c in alta(g1)]  # frontal Haar, sin ecualizar (E3)
        solo_respaldo = FRONTAL_FUSION is not None                              # con el detector combinado, giros y perfil de Haar solo si no encontró ninguna cara
        if (not items) if solo_respaldo else (vuelta % 2 == 0 or not items):   # giros: cada 2 vueltas (o solo de respaldo), a baja resolución
            e2 = min(1.0, ANCHO_GIROS / W); g2 = cv2.resize(gris, (int(W * e2), int(H * e2)), interpolation=cv2.INTER_AREA)
            items += [(tuple(int(v / e2) for v in c), 0) for c in giros(g2)]
        if (vuelta % 3 == 0) and not (solo_respaldo and items):                # perfil: cada 3 vueltas (no si ya hay caras y hay detector combinado)
            items += [(tuple(int(v / esc) for v in c), 0) for c in perfil(g1)]
        dets = [c for c, _ in _nms(items)]
        cajas = [tuple(p.caja) for p in seg.actualizar(dets)]
        cal = lista_calidad(seg.pistas, gris) if CALIDAD else []   # ≈ 0,2 ms por cara; entra en det_ms para que E49 lo mida
        dt = time.time() - t
        with LOCK: CAJAS = cajas; VCAJAS += 1; ESTADO["det_ms"] = int(dt * 1000)
        publicar_vuelta(vuelta, cal)
        time.sleep(max(0.0, INTERVALO - dt))


def mover(prev, cur, cajas, esc, escala=None):
    """Entre detecciones, las cajas siguen a la cara con flujo óptico (Lucas-Kanade) sobre 16 puntos de cada caja.
    Con `escala`, además del desplazamiento (mediana) se sigue el cambio de tamaño: raíz de la relación entre la dispersión de los puntos
    de ahora y la de antes, limitada a ±10 % por cuadro y solo si al menos 8 de los 16 puntos se siguieron bien."""
    escala = ESCALA_LK if escala is None else escala
    out = []
    for (x, y, w, h) in cajas:
        xs = np.linspace(x + w * 0.2, x + w * 0.8, 4); ys = np.linspace(y + h * 0.2, y + h * 0.8, 4)
        p0 = np.array([[a * esc, b * esc] for b in ys for a in xs], np.float32).reshape(-1, 1, 2)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(15, 15), maxLevel=2)
        ok = st.ravel() == 1
        if ok.sum() >= 4:
            d = np.median((p1 - p0)[ok].reshape(-1, 2), axis=0) / esc
            if abs(d[0]) < w and abs(d[1]) < h:
                s = 1.0
                if escala and ok.sum() >= 8:
                    q0 = p0[ok].reshape(-1, 2); q1 = p1[ok].reshape(-1, 2)
                    den = float(((q0 - q0.mean(0)) ** 2).sum())
                    if den > 1e-6: s = float(np.clip(np.sqrt(((q1 - q1.mean(0)) ** 2).sum() / den), 0.9, 1.1))
                cx, cy = x + w / 2 + d[0], y + h / 2 + d[1]; w, h = w * s, h * s; x, y = cx - w / 2, cy - h / 2
        out.append((x, y, w, h))
    return out


def acercar(origen, destino, k):
    """Para cada caja de `destino`, la caja de `origen` más cercana (a menos de 0,8 de su lado mayor) avanza una fracción k hacia ella.
    Una caja de destino sin pareja aparece tal cual; una de origen sin pareja desaparece (la retención ya la hace Seguimiento)."""
    out = []; libres = list(range(len(origen)))
    for t in destino:
        tx, ty = t[0] + t[2] / 2, t[1] + t[3] / 2; mejor, md = None, 1e9
        for i in libres:
            o = origen[i]; dist = ((o[0] + o[2] / 2 - tx) ** 2 + (o[1] + o[3] / 2 - ty) ** 2) ** 0.5
            if dist < md and dist < max(t[2], t[3]) * 0.8: mejor, md = i, dist
        if mejor is None: out.append(tuple(float(v) for v in t))
        else: libres.remove(mejor); out.append(tuple(float((1 - k) * a + k * b) for a, b in zip(origen[mejor], t)))
    return out


class CajasVivas:
    """Las cajas que se muestran, cuadro a cuadro (E39). `vivas` es lo que se esconde; `objetivo` es hacia donde van.
    Cada cuadro, las dos siguen a la cara con el flujo óptico. Al llegar una detección (que es de ≈ 0,3 s antes) el objetivo pasa a ser una mezcla
    de la caja que ya se sigue y de la detección (BETA), y la caja mostrada avanza K_ACERCAR de la distancia por cuadro en vez de saltar."""
    def __init__(self, beta=None, k=None, escala=None):
        self.beta = BETA if beta is None else beta; self.k = K_ACERCAR if k is None else k; self.escala = escala
        self.vivas = []; self.objetivo = []; self.ver = -1

    def paso(self, prev, cur, esc, cajas, v):
        if prev is not None:
            self.vivas = mover(prev, cur, self.vivas, esc, self.escala); self.objetivo = mover(prev, cur, self.objetivo, esc, self.escala)
        if v != self.ver: self.ver = v; self.objetivo = acercar(self.vivas, cajas, self.beta)
        self.vivas = acercar(self.vivas, self.objetivo, self.k)
        return self.vivas


def bucle(fuente):
    global ULTIMO_JPG, ULTIMO_FRAME, ULTIMO_CRUDO, N_CRUDO, ULTIMO_T
    es_foto = isinstance(fuente, str) and fuente.lower().endswith((".jpg", ".jpeg", ".png"))
    cam = None if es_foto else cv2.VideoCapture(fuente, cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY) if fuente == 0 else cv2.VideoCapture(fuente)
    foto = cv2.imread(fuente) if es_foto else None
    if not es_foto and not cam.isOpened():
        ESTADO["error"] = "No se pudo abrir la fuente de video (¿permiso de cámara?)"; return
    threading.Thread(target=hilo_deteccion, daemon=True).start()
    t0 = time.time(); n = 0; prev = None; seguidor = CajasVivas()
    while True:
        t_cuadro = time.time()
        if es_foto: frame = foto.copy(); time.sleep(0.05)
        else:
            ok, frame = cam.read()
            if not ok:
                if isinstance(fuente, str): cam.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
                time.sleep(0.05); continue
        if fuente == 0: frame = cv2.flip(frame, 1)   # efecto espejo de la cámara
        with LOCK:
            ULTIMO_CRUDO = frame; N_CRUDO += 1; e = dict(ESTADO); cajas, v = list(CAJAS), VCAJAS
        pq = 480 / frame.shape[1]; cur = cv2.cvtColor(cv2.resize(frame, (480, int(frame.shape[0] * pq))), cv2.COLOR_BGR2GRAY)
        cajas = seguidor.paso(prev, cur, pq, cajas, v); prev = cur   # las cajas siguen a la cara y se acercan a cada detección nueva sin saltar (E39)
        salida = frame.copy()
        if e["esconder"]: aplicar(salida, cajas, e["modo"], e["bloque"], e["fuerza"], e["color"], e["ruido"])
        ok, jpg = cv2.imencode(".jpg", salida, [cv2.IMWRITE_JPEG_QUALITY, 80])
        n += 1
        with LOCK:
            ULTIMO_JPG = jpg.tobytes(); ULTIMO_FRAME = salida; ULTIMO_T = time.time()
            ESTADO["n_caras"] = len(cajas)
            if time.time() - t0 >= 1: ESTADO["fps"] = round(n / (time.time() - t0), 1); n = 0; t0 = time.time()
        time.sleep(max(0.0, 1.0 / FPS_MAX - (time.time() - t_cuadro)))


PAGINA = """<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Desenfoque de privacidad</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1c1c1a;--mut:#6b6a66;--line:#dcdad3;--acc:#1f6f5c}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#20201e;--ink:#ecebe6;--mut:#9a988f;--line:#34332f;--acc:#5fc4a8}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
main{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:16px;padding:16px;max-width:1280px;margin:0 auto}
@media(max-width:800px){main{grid-template-columns:1fr}}
.video{background:#000;border-radius:10px;overflow:hidden;border:1px solid var(--line);aspect-ratio:16/9;display:flex}
.video img{width:100%;height:100%;object-fit:contain}
aside{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;align-self:start}
h1{font-size:17px;margin:0 0 12px}h2{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);margin:18px 0 8px}
label{display:flex;gap:10px;align-items:center;padding:8px 0;cursor:pointer}input[type=checkbox],input[type=radio]{accent-color:var(--acc);width:18px;height:18px}
.off{opacity:.45;cursor:not-allowed}
.sw input{position:absolute;opacity:0;width:0;height:0}
.pista{width:44px;height:24px;border-radius:12px;background:var(--line);position:relative;flex:none;transition:background .15s}
.pista::after{content:"";position:absolute;top:3px;left:3px;width:18px;height:18px;border-radius:50%;background:#fff;transition:left .15s}
.sw input:checked+.pista{background:var(--acc)}.sw input:checked+.pista::after{left:23px}
.sw input:focus-visible+.pista{outline:2px solid var(--acc);outline-offset:2px}
.chips{display:flex;flex-wrap:wrap;gap:4px 12px}.chips label{padding:4px 0}#tam.apagado,#fz.apagado,#tp.apagado,#rz.apagado,#cl.apagado{display:none}#como.apagado{opacity:.4;pointer-events:none}small{color:var(--mut)}
.num{font-size:34px;font-weight:600}button{width:100%;padding:10px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);font:inherit;cursor:pointer;margin-top:8px}
button:hover{border-color:var(--acc)}#err{color:#c0392b;margin-top:8px}
.video{position:relative}
#aviso{position:absolute;inset:0;display:none;align-items:center;justify-content:center;text-align:center;padding:24px;background:#111;color:#f1f0ea;font-size:22px;line-height:1.4}
#aviso small{display:block;margin-top:8px;font-size:15px;color:#b8b6ad}
</style></head><body><main>
<div class="video"><img id="vid" src="/video" alt="Video con blur"><div id="aviso" role="status" aria-live="polite"></div></div>
<aside>
<h1>Desenfoque de privacidad</h1>
<h2>Esconder</h2>
<label class="sw"><input type="checkbox" id="esconder" checked><span class="pista"></span><span id="txtesc">Sí, esconder</span></label>
<div id="como">
<h2>Cómo esconder</h2>
<select id="modo" style="width:100%;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);font:inherit;margin-bottom:6px">
<option value="desenfoque">Desenfoque (óvalo)</option><option value="pixelado">Pixelado (rectángulo)</option><option value="mosaico">Mosaico (rectángulo)</option><option value="tapado">Tapado sólido (óvalo)</option><option value="ruido">Ruido (óvalo)</option></select>
<div id="tam"><label style="display:block"><small>Tamaño del bloque: <b id="bv">16</b> × <b id="bv2">16</b> píxeles de la imagen. <span id="tamtxt">Cada bloque se pinta con su color promedio.</span></small>
<input type="range" id="bloque" min="4" max="64" step="1" value="16" style="width:100%"></label></div>
<div id="fz"><label style="display:block"><small>Intensidad del desenfoque: <b id="fv">1.0</b> (kernel gaussiano relativo al tamaño de la cara)</small>
<input type="range" id="fuerza" min="0.2" max="3" step="0.1" value="1" style="width:100%"></label></div>
<div id="tp"><label style="display:block"><small>Color del tapado</small>
<select id="color" style="width:100%;padding:8px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);font:inherit"><option value="negro">Negro</option><option value="blanco">Blanco</option><option value="promedio">Color promedio de la cara</option></select></label></div>
<div id="rz"><label style="display:block"><small>Intensidad del ruido: <b id="rv">80</b> %. Al 100 % es ruido puro (no queda nada de la cara); con poco ruido la cara se puede recuperar.</small>
<input type="range" id="ruido" min="10" max="100" step="5" value="80" style="width:100%"></label></div>
<h2>Detectado ahora</h2>
<div><span class="num" id="n">0</span> <span>caras</span> · <small id="fps"></small></div>
<h2>Calidad</h2>
<ul id="cal" style="margin:0;padding-left:18px;line-height:1.45;height:calc(3*1.45em);overflow:hidden"><li>—</li></ul>
<button id="cap">Guardar captura</button><small id="msg"></small>
<button id="sig" style="display:none;background:var(--acc);color:#fff;border-color:var(--acc);font-weight:600">Siguiente: reconocer transformación →</button>
<div id="err"></div>
</aside></main>
<section id="p2" style="display:none;max-width:1280px;margin:0 auto;padding:16px">
<div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:12px">
<button id="atras" style="width:auto;margin:0;padding:10px 16px">← Volver a la cámara</button>
<button id="rec" style="width:auto;margin:0;padding:10px 18px;background:#d93030;color:#fff;border-color:#d93030;font-weight:600">Reconocer transformación</button>
<button id="meta" style="width:auto;margin:0;padding:10px 16px">Comprobar metadatos</button>
<span id="estado2" style="color:var(--mut)"></span></div>
<div class="video" style="aspect-ratio:auto;min-height:240px"><img id="foto" alt="Foto capturada" style="width:100%;height:auto;max-height:78vh;object-fit:contain"></div>
<ul id="lista" style="margin:12px 0 0;padding-left:20px"></ul>
<div id="panelmeta" style="display:none;margin-top:16px;padding:14px 18px;border:1px solid var(--mut);border-radius:10px"></div>
</section>
<script>
const $=id=>document.getElementById(id);
async function envia(){await fetch('/estado',{method:'POST',body:JSON.stringify({esconder:$('esconder').checked,
modo:$('modo').value,bloque:+$('bloque').value,fuerza:+$('fuerza').value,color:$('color').value,ruido:+$('ruido').value})})}
function vista(){const on=$('esconder').checked;$('txtesc').textContent=on?'Sí, esconder':'No, mostrar todo';
$('como').classList.toggle('apagado',!on);$('modo').disabled=!on;const m=$('modo').value;$('tam').classList.toggle('apagado',m!=='pixelado'&&m!=='mosaico');$('tamtxt').textContent=m==='mosaico'?'Los bloques de la cara se revuelven (semilla fija 42; se puede deshacer).':'Cada bloque se pinta con su color promedio.';$('fz').classList.toggle('apagado',m!=='desenfoque');$('tp').classList.toggle('apagado',m!=='tapado');$('rz').classList.toggle('apagado',m!=='ruido');$('rv').textContent=$('ruido').value;$('bv').textContent=$('bv2').textContent=$('bloque').value;$('fv').textContent=(+$('fuerza').value).toFixed(1)}
['esconder'].forEach(i=>$(i).onchange=()=>{vista();envia()});vista();envia();['modo','color'].forEach(i=>$(i).onchange=()=>{vista();envia()});['bloque','fuerza','ruido'].forEach(i=>$(i).oninput=()=>{vista();envia()});
$('cap').onclick=async()=>{const r=await (await fetch('/captura',{method:'POST'})).json();$('msg').textContent=' '+(r.ruta||r.error);$('sig').style.display=r.ruta?'block':'none'}
$('sig').onclick=()=>{document.querySelector('main').style.display='none';$('p2').style.display='block';$('foto').src='/captura.jpg?'+Date.now();$('lista').innerHTML='';$('estado2').textContent='Esta es la foto que tomaste. Pulsa «Reconocer transformación».'}
$('meta').onclick=async()=>{const p=$('panelmeta');p.style.display='block';p.textContent='Leyendo el archivo…';
try{const r=await (await fetch('/metadatos',{method:'POST'})).json();p.textContent='';
const t=(x,s)=>{const e=document.createElement(x);e.textContent=s;p.appendChild(e);return e};
if(r.error){t('p',r.error);return}
t('h3',r.limpio?'Metadatos limpios: el archivo no trae pistas':'Atención: el archivo trae datos extra').style.margin='0 0 8px';
t('p','Esto es lo único que recibe el reconocedor: '+r.archivo+' · '+r.bytes+' bytes · '+r.ancho+'×'+r.alto+' px.');
t('p','Huella SHA-256: '+r.sha256).style.wordBreak='break-all';
t('p','EXIF o XMP: '+(r.exif?'sí':'no')+' · Comentario: '+(r.comentario?'sí':'no')+' · Bytes después del final de la imagen: '+r.bytes_sobrantes+' · Palabras de tipo o de caja halladas: '+(r.palabras_halladas.length?r.palabras_halladas.join(', '):'ninguna'));
r.problemas.forEach(g=>t('p','⚠ '+g));
t('p','Partes del archivo: '+r.marcadores.map(g=>g.marcador+' ('+g.bytes+' B)').join('; '));
t('p','Palabras buscadas: '+r.palabras_buscadas.join(', ')+'.').style.color='var(--mut)';
t('p','El reconocedor recibe solo los píxeles de este archivo. La app no le pasa el modo, las cajas ni los parámetros con que escondió la cara.').style.fontWeight='600'}
catch(e){p.textContent='Error: '+e}}
$('atras').onclick=()=>{$('p2').style.display='none';document.querySelector('main').style.display='grid'}
$('rec').onclick=async()=>{$('rec').disabled=true;$('estado2').textContent='Analizando la foto…';$('lista').innerHTML='';
try{const r=await (await fetch('/reconocer',{method:'POST'})).json();
if(r.error){$('estado2').textContent=r.error}else{$('foto').src='/reconocida.jpg?'+Date.now();
$('estado2').textContent=r.n?('Se encontraron '+r.n+' zonas transformadas ('+r.segundos+' s). En rojo, dónde y de qué tipo.'):('No se encontró ninguna transformación ('+r.segundos+' s).');
r.regiones.forEach(g=>{const li=document.createElement('li');li.textContent=g.nombre+' · caja '+g.caja.join(', ');$('lista').appendChild(li)})}}
catch(e){$('estado2').textContent='Error: '+e}$('rec').disabled=false}
let estaba='ok';
function aviso(t,peq){const a=$('aviso');if(!t){a.style.display='none';return}a.innerHTML='<div>'+t+(peq?'<small>'+peq+'</small>':'')+'</div>';a.style.display='flex'}
const num=(v,d)=>(+v).toFixed(d).replace('.',',');
function panelCalidad(e){const ul=$('cal');ul.textContent='';const li=t=>{const x=document.createElement('li');x.textContent=t;x.style.whiteSpace='nowrap';x.style.overflow='hidden';x.style.textOverflow='ellipsis';ul.appendChild(x)};   // D23: «—» sin caras o sin cámara
if(!e){li('—');return}if(!e.calidad_activa){li('Calidad apagada');return}if(e.camara!=='ok'||!e.calidad||!e.calidad.length){li('—');return}
e.calidad.forEach((c,i)=>li('Cara '+(i+1)+': nitidez '+num(c.nitidez,1)+' · brillo '+num(c.brillo,0)+' · '+c.alto_cara+' px'))}
setInterval(async()=>{let e;try{e=await (await fetch('/estado',{cache:'no-store'})).json()}catch(_){panelCalidad(null);estaba='apagada';aviso('La aplicación está apagada.','Enciéndela para volver a ver el video.');return}
panelCalidad(e);$('n').textContent=e.n_caras;$('fps').textContent=e.fps+' cuadros/s · detección '+e.det_ms+' ms';$('err').textContent=e.error;
if(e.camara!=='ok'){estaba='sin_camara';aviso('Por favor activar cámara.','Revisa el permiso de cámara y que ninguna otra aplicación la esté usando.');return}
if(estaba!=='ok'){$('vid').src='/video?'+Date.now()}estaba='ok';aviso('')},500);
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            b = PAGINA.encode(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        elif self.path == "/estado":
            with LOCK: e = dict(ESTADO); e["camara"] = "ok" if time.time() - ULTIMO_T < SIN_CAMARA_S else "sin_camara"
            self._json(e)
        elif self.path.split("?")[0] == "/video":
            self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=cuadro"); self.end_headers()
            try:
                while True:
                    with LOCK: j = ULTIMO_JPG
                    if j:
                        self.wfile.write(b"--cuadro\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                    time.sleep(0.04)
            except (BrokenPipeError, ConnectionResetError): pass
        elif self.path.startswith("/captura.jpg") or self.path.startswith("/reconocida.jpg"):
            with LOCK: ruta = ULTIMA_CAPTURA; rec = RECONOCIDA
            if self.path.startswith("/captura.jpg"): j = open(ruta, "rb").read() if ruta and os.path.exists(ruta) else None
            else: j = rec
            if j is None: return self.send_error(404)
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Content-Length", str(len(j))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(j)
        else: self.send_error(404)

    def do_POST(self):
        global ULTIMA_CAPTURA, RECONOCIDA
        n = int(self.headers.get("Content-Length") or 0); cuerpo = self.rfile.read(n) if n else b""
        if self.path == "/estado":
            d = json.loads(cuerpo or b"{}")
            with LOCK:
                for k in ("esconder",):
                    if k in d: ESTADO[k] = bool(d[k])
                if isinstance(d.get("bloque"), int) and 4 <= d["bloque"] <= 64: ESTADO["bloque"] = d["bloque"]
                if isinstance(d.get("fuerza"), (int, float)) and 0.2 <= d["fuerza"] <= 3.0: ESTADO["fuerza"] = float(d["fuerza"])
                if d.get("modo") in ("desenfoque", "pixelado", "mosaico", "tapado", "ruido"): ESTADO["modo"] = d["modo"]   # sin campo «semilla»: es fija (D23)
                if d.get("color") in ("negro", "blanco", "promedio"): ESTADO["color"] = d["color"]
                if isinstance(d.get("ruido"), (int, float)) and 10 <= d["ruido"] <= 100: ESTADO["ruido"] = float(d["ruido"])
            self._json({"ok": True})
        elif self.path == "/captura":
            with LOCK: f = None if ULTIMO_FRAME is None else ULTIMO_FRAME.copy()
            if f is None: return self._json({"error": "Todavía no hay imagen"})
            os.makedirs("salidas_demo", exist_ok=True); ruta = time.strftime("salidas_demo/captura-%Y%m%d-%H%M%S.jpg")
            cv2.imwrite(ruta, f)
            with LOCK: ULTIMA_CAPTURA = ruta; RECONOCIDA = None
            self._json({"ruta": ruta})
        elif self.path == "/reconocer":
            with LOCK: ruta = ULTIMA_CAPTURA
            if not ruta or not os.path.exists(ruta): return self._json({"error": "Primero toma una captura."})
            if not RT.disponible(): return self._json({"error": "Falta el modelo del revisor (modelos/revisor_v2.pkl). Cómo entrenarlo: borradores/guia-reproducir.md."})
            t0 = time.time(); out, rs = RT.reconocer(cv2.imread(ruta), experimental=REVISOR_EXPERIMENTAL); ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])
            with LOCK: RECONOCIDA = jpg.tobytes()
            self._json({"n": len(rs), "segundos": round(time.time() - t0, 1), "regiones": [{"tipo": r["tipo"], "nombre": r["nombre"], "caja": [int(v) for v in r["region"]]} for r in rs]})
        elif self.path == "/metadatos":
            with LOCK: ruta = ULTIMA_CAPTURA
            if not ruta or not os.path.exists(ruta): return self._json({"error": "Primero toma una captura."})
            try: self._json(CM.inspeccionar(ruta))
            except ValueError as e: self._json({"error": str(e)})
        else: self.send_error(404)


def opciones(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--fuente", default="0"); ap.add_argument("--puerto", type=int, default=8765)
    ap.add_argument("--detector", choices=["fusion", "haar"], default="fusion", help="fusion: detector combinado (E15, hace falta el modelo); haar: el anterior")
    ap.add_argument("--modelo", default="modelos/fusion_lbp_giros30.pkl", help="por defecto LBP 80 px + giros ±30° (D22); si falta, modelos/fusion_rapido.pkl"); ap.add_argument("--umbral", type=float, default=0.1, help="0,1 = modo privacidad (E14); 0,2 = menos falsos positivos")
    ap.add_argument("--revisor-experimental", action="store_true", help="Activa la variante de reconocimiento E46")
    ap.add_argument("--registro-calidad", metavar="ARCHIVO", help="escribe la calidad de cada cara en este CSV (D23; sugerido: salidas_demo/calidad.csv, fuera de git)")
    ap.add_argument("--sin-calidad", action="store_true", help="no mide ni registra la calidad (gana sobre --registro-calidad)")
    return ap.parse_args(argv)


def configurar(a):
    """Fija los globales que dependen de las opciones (también lo usan las pruebas)."""
    global REVISOR_EXPERIMENTAL, CALIDAD, REGISTRO
    REVISOR_EXPERIMENTAL = a.revisor_experimental
    CALIDAD = not a.sin_calidad; REGISTRO = None
    with LOCK: ESTADO["calidad_activa"] = CALIDAD; ESTADO["calidad"] = []
    if CALIDAD and a.registro_calidad:
        carpeta = os.path.dirname(a.registro_calidad)
        try:
            if carpeta: os.makedirs(carpeta, exist_ok=True)
        except OSError: pass   # si no se puede, el Registro avisa una vez al escribir y la app sigue
        REGISTRO = calidad.Registro(a.registro_calidad)


def cerrar_registro():
    if REGISTRO is not None: REGISTRO.cerrar()


if __name__ == "__main__":
    a = opciones(); fuente = int(a.fuente) if a.fuente.isdigit() else a.fuente
    ESTADO["fuente"] = str(fuente)
    configurar(a); atexit.register(cerrar_registro)
    if a.detector == "fusion":
        if a.modelo == "modelos/fusion_lbp_giros30.pkl" and not os.path.exists(a.modelo) and os.path.exists("modelos/fusion_rapido.pkl"):
            print(f"AVISO: falta {a.modelo} (D22, ver borradores/guia-reproducir.md); uso modelos/fusion_rapido.pkl.", flush=True); a.modelo = "modelos/fusion_rapido.pkl"
        if os.path.exists(a.modelo) and os.path.exists("modelos/hogsvm_cara.npz"):
            from detector_fusion import cargar_detector
            try: FRONTAL_FUSION = cargar_detector(a.umbral, a.modelo); print(f"Detector combinado: {a.modelo}, umbral {a.umbral}", flush=True)
            except FileNotFoundError as err: print(f"AVISO: {err}. Uso Haar.", flush=True)   # p. ej. el modelo pide la cascada LBP (D21) y falta modelos/cascada_lbp.pkl
        else: print("AVISO: faltan los modelos del detector combinado (modelos/); uso Haar. Cómo entrenarlos: README.md, sección «Detector de la cara principal».", flush=True)
    else: print("Detector Haar (--detector haar)", flush=True)
    threading.Thread(target=bucle, args=(fuente,), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.puerto), H)   # solo local: no se expone a la red
    print(f"Listo en http://localhost:{a.puerto}  (Ctrl+C para salir)", flush=True)
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally: cerrar_registro()
