"""Calidad de una cara (punto 5, D23): nitidez (varianza del Laplaciano) y brillo, y un registro CSV.
Sin redes neuronales: una convolución 3×3 y una media. La CLI no detecta caras (no depende de los modelos).

Uso:  python src/calidad.py RUTA [RUTA ...] [--caja X,Y,W,H] [--registro ARCHIVO]
  RUTA: imágenes o carpetas (sin subcarpetas; .jpg, .jpeg y .png en orden alfabético).
  --caja: mide solo esa caja; exige exactamente un RUTA y que sea un archivo.
  Salida estándar: CSV con encabezado. Códigos: 0 todo medido, 1 alguna imagen ilegible o caja vacía, 2 error de uso.
Privacidad: el registro no guarda rutas, nombres de archivo ni imágenes; cada imagen se identifica por su SHA-256.
Va en salidas_demo/ (fuera de git)."""
import argparse, csv, datetime, hashlib, os, sys, threading, time

import cv2
import numpy as np

ALTO_NORM = 96                       # la nitidez se mide con la cara llevada a este alto: así una cara grande y una chica se comparan
COLUMNAS = ["fecha_hora", "origen", "id", "cara", "x", "y", "w", "h", "alto_cara", "nitidez", "brillo"]
EXTENSIONES = (".jpg", ".jpeg", ".png")


def medir(gris, caja=None):
    """{"nitidez", "brillo", "alto_cara"} de la caja (x, y, w, h) sin margen, recortada a la imagen; sin caja, la imagen entera.
    None si la caja queda vacía al recortarla."""
    H, W = gris.shape[:2]
    if caja is None: x0, y0, x1, y1 = 0, 0, W, H
    else:
        x, y, w, h = (int(round(v)) for v in caja)
        if w <= 0 or h <= 0: return None
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0: return None
    r = gris[y0:y1, x0:x1]; alto, ancho = r.shape[:2]
    if alto != ALTO_NORM:
        s = ALTO_NORM / alto
        n = cv2.resize(r, (max(1, int(round(ancho * s))), ALTO_NORM), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    else: n = r
    nitidez = float(cv2.Laplacian(n, cv2.CV_64F, ksize=1).var())   # núcleo [[0,1,0],[1,-4,1],[0,1,0]]
    return {"nitidez": round(nitidez, 2), "brillo": round(float(r.mean()), 2), "alto_cara": int(alto)}


def medir_caras(gris, cajas):
    """Lista de mediciones [{"caja": [x, y, w, h], ...}], una por caja no vacía."""
    res = []
    for c in cajas:
        m = medir(gris, c)
        if m is not None: res.append({"caja": [int(round(v)) for v in c], **m})
    return res


def ahora():
    """Hora local ISO 8601 con desfase de zona, sin fracciones de segundo (aclaración 7)."""
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


class Registro:
    """Agrega filas a un CSV. Escribe el encabezado si el archivo no existe o está vacío.
    Al agregar filas comprueba si hay ≥ cada_filas pendientes o pasaron ≥ cada_s segundos, y si es así guarda; al cerrar, siempre
    (no hay temporizador: si dejan de llegar filas, lo pendiente espera). Si no se puede escribir, avisa UNA vez y descarta las filas.
    Seguro entre hilos: la app agrega desde el hilo de detección y cierra desde el principal."""

    def __init__(self, ruta, cada_s=5.0, cada_filas=20):
        self.ruta, self.cada_s, self.cada_filas = ruta, cada_s, cada_filas
        self.pend = []; self.ultimo = time.monotonic(); self.roto = False; self.cerrado = False
        self.candado = threading.Lock()

    def agregar(self, filas):
        with self.candado:
            if self.cerrado or self.roto: return
            f = ahora(); self.pend += [{**r, "fecha_hora": f} for r in filas]
            if len(self.pend) >= self.cada_filas or time.monotonic() - self.ultimo >= self.cada_s: self._vaciar()

    def cerrar(self):
        with self.candado:
            if not self.cerrado and not self.roto: self._vaciar()
            self.cerrado = True

    def _vaciar(self):
        filas, self.pend = self.pend, []; self.ultimo = time.monotonic()
        if not filas: return
        try:
            nuevo = not os.path.exists(self.ruta) or os.path.getsize(self.ruta) == 0
            with open(self.ruta, "a", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, COLUMNAS, extrasaction="ignore", lineterminator="\n")
                if nuevo: w.writeheader()
                w.writerows(filas)
        except OSError as e:
            self.roto = True
            print(f"AVISO: no se pudo escribir el registro de calidad ({e.__class__.__name__}); se sigue midiendo sin registrar.", file=sys.stderr, flush=True)


def _caja(texto):
    partes = texto.split(",")
    if len(partes) != 4: raise argparse.ArgumentTypeError("se esperan 4 enteros: X,Y,W,H")
    try: return tuple(int(p) for p in partes)
    except ValueError: raise argparse.ArgumentTypeError("se esperan 4 enteros: X,Y,W,H")


def _archivos(rutas):
    for r in rutas:
        if os.path.isdir(r):
            for n in sorted(os.listdir(r)):
                p = os.path.join(r, n)
                if os.path.isfile(p) and n.lower().endswith(EXTENSIONES): yield p
        else: yield r


def _leer(ruta):
    """(bytes del archivo, imagen BGR o None). Se lee una sola vez: el hash corresponde a lo medido.
    cv2.imdecode con IMREAD_COLOR aplica el giro EXIF igual que imread (comprobado en test_cli_giro_exif) y lee bien rutas con tildes."""
    with open(ruta, "rb") as fh: datos = fh.read()
    return datos, cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)


def main(argv=None):
    for s in (sys.stdout, sys.stderr):   # una consola que no es UTF-8 (p. ej. cp932) no debe romper la CLI por una tilde en un aviso
        try: s.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError): pass
    ap = argparse.ArgumentParser(description="Nitidez y brillo de imágenes (o de una caja). No detecta caras.")
    ap.add_argument("rutas", nargs="+", metavar="RUTA", help="imágenes o carpetas")
    ap.add_argument("--caja", type=_caja, help="X,Y,W,H: mide solo esa caja (un solo archivo)")
    ap.add_argument("--registro", metavar="ARCHIVO", help="además, agrega las filas a este CSV")
    try:
        a = ap.parse_args(argv)
        if a.caja is not None and (len(a.rutas) != 1 or os.path.isdir(a.rutas[0])):
            ap.error("--caja exige exactamente un RUTA y que sea un archivo")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    w = csv.DictWriter(sys.stdout, COLUMNAS, lineterminator="\n"); w.writeheader()
    filas, codigo = [], 0
    for ruta in _archivos(a.rutas):
        try: datos, img = _leer(ruta)
        except OSError: datos, img = None, None
        if img is None:
            print(f"AVISO: no se pudo leer {ruta}", file=sys.stderr); codigo = 1; continue
        m = medir(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), a.caja)
        if m is None:
            print(f"AVISO: la caja queda vacía en {ruta}", file=sys.stderr); codigo = 1; continue
        x, y, ww, hh = a.caja if a.caja else ("", "", "", "")
        fila = {"fecha_hora": ahora(), "origen": "cli", "id": hashlib.sha256(datos).hexdigest(), "cara": 0,
                "x": x, "y": y, "w": ww, "h": hh, **m}
        w.writerow(fila); filas.append(fila)
    sys.stdout.flush()
    if a.registro and filas:
        r = Registro(a.registro); r.agregar(filas); r.cerrar()
    return codigo


if __name__ == "__main__":
    sys.exit(main())
