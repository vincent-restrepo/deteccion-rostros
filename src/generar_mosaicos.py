"""Solo para E50 (punto 5, D23): ¿el revisor marca un mosaico como alteración, y con qué tipo? No toca generar_alteraciones.py
ni el revisor: reutiliza su lectura de caras y escribe el mismo formato de etiquetas, con tipo "mosaico" en rectángulo.

Uso:
  python src/generar_mosaicos.py generar val N [semilla]   → datos/alteradas_mosaico/val/{imgs/*.jpg, etiquetas.jsonl} (fuera de git)
  python src/generar_mosaicos.py medir val [N]             → recall de la localización (IoU ≥ 0,5) y tipos asignados por:
        reglas de píxeles (analisis_pixeles), revisor combinado base y revisor combinado experimental (E46), por separado.
Solo `val` (protocolo de AGENTS.md §4). Las ediciones siguen la lógica del generador: caras ≥ 48 px (D1), bloque y margen al azar."""
import collections, csv, json, os, random, sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ediciones import editar
from generar_alteraciones import BLOQUES, P_CARA, caras, iou

CARPETA = "datos/alteradas_mosaico"
SEMILLA = 20261201   # propuesta para E50 (se confirma al definir el experimento)


def generar(div, n, sem):
    from rutas import exigir
    exigir("datos/division_wider.csv", "Primero: python src/dividir_wider.py (ver README.md).")
    exigir("entradas/wider-yolo/images", "Descarga WIDER: ver README.md, sección «Datos».")
    rng = random.Random(sem)
    rutas = [r["ruta"] for r in csv.DictReader(open("datos/division_wider.csv")) if r["division"] == div]
    rng.shuffle(rutas); carpeta = f"{CARPETA}/{div}"; os.makedirs(f"{carpeta}/imgs", exist_ok=True); hechas = 0
    with open(f"{carpeta}/etiquetas.jsonl", "w") as sal:
        for ruta in rutas:
            if hechas >= n: break
            im = cv2.imread(ruta)
            if im is None: continue
            H, W = im.shape[:2]; cs = caras(ruta, W, H)
            if not cs: continue
            salida = im.copy(); regiones = []; sin = []
            for c in cs:
                if rng.random() > P_CARA: sin.append(list(c)); continue
                prm = {"margen": round(rng.uniform(0.0, 0.35), 3), "bloque": rng.choice(BLOQUES), "forma": "rect"}
                reg = editar(salida, c, "mosaico", **prm)
                if reg is None or any(iou(reg, r["region"]) > 0.3 for r in regiones): continue
                b = prm["bloque"]; revuelto = ((reg[2] - reg[0]) // b) * ((reg[3] - reg[1]) // b) >= 2   # con < 2 bloques completos quedó pixelada (§2.1)
                regiones.append({"region": list(reg), "tipo": "mosaico", "params": prm, "cara": list(c), "revuelto": revuelto})
            if not regiones: continue                              # E50 mide mosaicos: solo imágenes con al menos uno
            hechas += 1; q = rng.randint(70, 98); nombre = os.path.basename(ruta)
            cv2.imwrite(f"{carpeta}/imgs/{nombre}", salida, [cv2.IMWRITE_JPEG_QUALITY, q])
            sal.write(json.dumps({"archivo": nombre, "origen": ruta, "ancho": W, "alto": H, "jpeg_q": q, "regiones": regiones,
                                  "caras_sin_editar": sin, "semilla": sem}) + "\n")
    print(div, "imágenes generadas:", hechas, "semilla:", sem)


def medir(div, n=None):
    import analisis_pixeles, reconocer_transformacion as RT
    if not RT.disponible():
        print("Falta el modelo del revisor (modelos/revisor_v2.pkl). Cómo entrenarlo: borradores/guia-reproducir.md.", file=sys.stderr); return 1
    L = [json.loads(l) for l in open(f"{CARPETA}/{div}/etiquetas.jsonl")][:n]
    metodos = {"reglas": lambda im: analisis_pixeles.analizar(im),
               "combinado_base": lambda im: RT.reconocer(im, experimental=False)[1],
               "combinado_experimental": lambda im: RT.reconocer(im, experimental=True)[1]}
    for nombre, f in metodos.items():
        cuenta = {g: [0, 0, collections.Counter()] for g in ("revueltos", "quedaron pixelados")}; falsas = 0
        for e in L:
            im = cv2.imread(f"{CARPETA}/{div}/imgs/{e['archivo']}"); det = f(im); usadas = set()
            for r in e["regiones"]:
                c = cuenta["revueltos" if r.get("revuelto", True) else "quedaron pixelados"]; c[1] += 1
                mejor = max(((iou(r["region"], d["region"]), j) for j, d in enumerate(det) if j not in usadas), default=(0, None))
                if mejor[0] >= 0.5: c[0] += 1; usadas.add(mejor[1]); c[2][det[mejor[1]]["tipo"]] += 1
                else: c[2]["(no hallada)"] += 1
            falsas += len(det) - len(usadas)
        print(f"{nombre}: {len(L)} imágenes · otras regiones marcadas {falsas}", flush=True)
        for g, (hall, total, tipos) in cuenta.items():
            print(f"  {g}: recall de la localización {hall / max(1, total):.3f} ({hall}/{total}) · tipos asignados {dict(tipos.most_common())}", flush=True)
    return 0


if __name__ == "__main__":
    orden = sys.argv[1] if len(sys.argv) > 1 else ""
    if orden == "generar" and len(sys.argv) >= 4:
        generar(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else SEMILLA)
    elif orden == "medir" and len(sys.argv) >= 3:
        sys.exit(medir(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None))
    else:
        print(__doc__); sys.exit(2)
