"""Punto 5 · calidad (escenarios C1–C6, C12 y C13 de especificaciones/punto5-mosaico-calidad.md, más pruebas de medir y Registro).
La CLI se prueba llamando a main(argv) en el mismo proceso; los registros van a tmp_path; imágenes sintéticas."""
import csv, hashlib, io, re, threading

import cv2
import numpy as np
import pytest

import calidad
from calidad import Registro, main, medir
from conftest import cara_sintetica, img_sintetica

ENCABEZADO = "fecha_hora,origen,id,cara,x,y,w,h,alto_cara,nitidez,brillo"


def filas_csv(texto):
    return list(csv.DictReader(io.StringIO(texto)))


# --- medidas -----------------------------------------------------------------------------------------------------------

def test_bdd_C1_nitidez_independiente_del_tamano():
    # Given la misma cara sintética dibujada dos veces, a 96 px y a 192 px de alto (no una reducida de la otra)
    a, b = cara_sintetica(96), cara_sintetica(192)
    # When se mide la calidad de cada una
    na, nb = medir(a)["nitidez"], medir(b)["nitidez"]
    # Then las nitideces difieren en menos de un 15 %
    assert na > 0 and abs(na - nb) / max(na, nb) < 0.15


def test_bdd_C2_imagen_plana():
    # Given una imagen totalmente negra
    g = np.zeros((120, 160), np.uint8)
    # When se mide la calidad / Then la nitidez es 0 y el brillo es 0, sin errores
    m = medir(g)
    assert m["nitidez"] == 0 and m["brillo"] == 0 and m["alto_cara"] == 120


def test_bdd_C3_desenfoque_baja_nitidez():
    # Given una cara sintética con bordes marcados
    g = cara_sintetica(160)
    # When se mide antes y después de desenfocarla
    antes = medir(g)["nitidez"]; despues = medir(cv2.GaussianBlur(g, (0, 0), 3))["nitidez"]
    # Then la nitidez de después es menor que la de antes
    assert despues < antes


def test_medir_caja_recortada_vacia_y_alto():
    g = img_sintetica(100, 100, canales=None)
    m = medir(g, (80, 80, 50, 40))                     # se sale en parte: se recorta a 20×20
    assert m["alto_cara"] == 20
    assert medir(g, (200, 200, 10, 10)) is None         # totalmente fuera
    assert medir(g, (10, 10, 0, 10)) is None            # w ≤ 0
    m = medir(g, (0, 0, 50, 300)); assert m["alto_cara"] == 100
    assert all(round(v, 2) == v for v in (m["nitidez"], m["brillo"]))


def test_medir_brillo_sin_normalizar():
    g = np.full((50, 50), 77, np.uint8)
    assert medir(g)["brillo"] == 77.0


def test_medir_caras_salta_las_vacias():
    g = img_sintetica(100, 100, canales=None)
    res = calidad.medir_caras(g, [(10, 10, 30, 30), (500, 500, 5, 5)])
    assert len(res) == 1 and res[0]["caja"] == [10, 10, 30, 30]


# --- Registro ----------------------------------------------------------------------------------------------------------

def fila(i=0):
    return {"origen": "app", "id": i, "cara": 0, "x": 1, "y": 2, "w": 3, "h": 4, "alto_cara": 4, "nitidez": 1.5, "brillo": 2.25}


def test_registro_encabezado_una_vez_y_zona(tmp_path):
    ruta = tmp_path / "r.csv"; ruta.write_text("")                   # archivo vacío: lleva encabezado
    r = Registro(str(ruta)); r.agregar([fila(1)]); r.cerrar()
    r = Registro(str(ruta)); r.agregar([fila(2)]); r.cerrar()         # ya existe: no repite encabezado
    lineas = ruta.read_text(encoding="utf-8").splitlines()
    assert lineas[0] == ENCABEZADO and lineas.count(ENCABEZADO) == 1 and len(lineas) == 3
    assert all(re.search(r"T\d\d:\d\d:\d\d[+-]\d\d:\d\d$", f["fecha_hora"]) for f in filas_csv(ruta.read_text(encoding="utf-8")))


def test_registro_vacia_a_las_20_filas(tmp_path):
    ruta = tmp_path / "r.csv"; r = Registro(str(ruta), cada_s=3600)
    r.agregar([fila(i) for i in range(19)]); assert not ruta.exists()
    r.agregar([fila(19)]); assert len(ruta.read_text(encoding="utf-8").splitlines()) == 21
    r.agregar([fila(20)]); r.cerrar(); assert len(ruta.read_text(encoding="utf-8").splitlines()) == 22


def test_registro_vacia_por_tiempo_al_agregar(tmp_path, monkeypatch):
    reloj = [1000.0]; monkeypatch.setattr(calidad.time, "monotonic", lambda: reloj[0])
    ruta = tmp_path / "r.csv"; r = Registro(str(ruta))
    r.agregar([fila(0)]); assert not ruta.exists()
    reloj[0] += 5.1; r.agregar([fila(1)]); assert len(ruta.read_text(encoding="utf-8").splitlines()) == 3
    r.cerrar()


def test_registro_error_avisa_una_vez(tmp_path, capsys):
    (tmp_path / "archivo").write_text("x")
    r = Registro(str(tmp_path / "archivo" / "r.csv"), cada_filas=1)   # ruta dentro de un archivo: OSError
    r.agregar([fila(0)]); r.agregar([fila(1)]); r.cerrar()
    assert r.roto and capsys.readouterr().err.count("AVISO") == 1


def test_registro_hilos_y_cierre(tmp_path):
    ruta = tmp_path / "r.csv"; r = Registro(str(ruta), cada_filas=7)
    hs = [threading.Thread(target=lambda k=k: [r.agregar([fila(k * 100 + i)]) for i in range(50)]) for k in range(4)]
    [h.start() for h in hs]; [h.join() for h in hs]; r.cerrar()
    r.agregar([fila(999)])                                                # después de cerrar no escribe
    lineas = ruta.read_text(encoding="utf-8").splitlines()
    assert lineas.count(ENCABEZADO) == 1 and len(lineas) == 201


# --- CLI -----------------------------------------------------------------------------------------------------------------

def guardar(ruta, img):
    assert cv2.imwrite(str(ruta), img)
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def test_bdd_C4_cli_registro_sin_rutas(tmp_path, capsys):
    # Given una carpeta con dos imágenes sintéticas llamadas ana.jpg y luis.png
    d = tmp_path / "fotos"; d.mkdir()
    h1 = guardar(d / "ana.jpg", img_sintetica(60, 80, semilla=1)); h2 = guardar(d / "luis.png", img_sintetica(50, 40, semilla=2))
    reg = tmp_path / "registro.csv"
    # When se ejecuta calidad.py sobre la carpeta con --registro
    codigo = main([str(d), "--registro", str(reg)])
    # Then el código de salida es 0
    assert codigo == 0
    # And el archivo tiene un encabezado y 2 filas con origen=cli y el SHA-256 de cada imagen
    texto = reg.read_text(encoding="utf-8"); filas = filas_csv(texto)
    assert texto.splitlines()[0] == ENCABEZADO and len(filas) == 2
    assert [f["origen"] for f in filas] == ["cli", "cli"] and [f["id"] for f in filas] == [h1, h2]
    assert all(f["x"] == "" and f["cara"] == "0" for f in filas)
    # And el archivo no contiene ana ni luis
    assert "ana" not in texto and "luis" not in texto
    assert len(filas_csv(capsys.readouterr().out)) == 2                  # también por la salida estándar


def test_bdd_C5_imagen_rota(tmp_path, capsys):
    # Given una carpeta con una imagen válida y un archivo .jpg corrupto
    d = tmp_path / "c"; d.mkdir(); guardar(d / "a.png", img_sintetica(30, 30)); (d / "b.jpg").write_bytes(b"no es jpg!")
    # When se ejecuta calidad.py sobre la carpeta
    codigo = main([str(d)]); sal = capsys.readouterr()
    # Then el código de salida es 1 / And la salida estándar tiene 1 fila y stderr tiene un aviso
    assert codigo == 1 and len(filas_csv(sal.out)) == 1 and len(sal.err.strip().splitlines()) == 1


def test_bdd_C6_caja_con_varias_imagenes(tmp_path, capsys):
    # Given dos imágenes sintéticas
    a, b = tmp_path / "a.png", tmp_path / "b.png"; guardar(a, img_sintetica(30, 30)); guardar(b, img_sintetica(30, 30))
    # When se ejecuta calidad.py con las dos y --caja 0,0,10,10
    codigo = main([str(a), str(b), "--caja", "0,0,10,10"])
    # Then el código de salida es 2 y no se escribe ninguna fila
    assert codigo == 2 and capsys.readouterr().out == ""


def test_bdd_C12_caja_con_carpeta(tmp_path, capsys):
    # Given una carpeta con una sola imagen sintética
    d = tmp_path / "d"; d.mkdir(); guardar(d / "a.png", img_sintetica(30, 30))
    # When se ejecuta calidad.py sobre la carpeta con --caja 0,0,10,10 / Then código 2 y ninguna fila
    assert main([str(d), "--caja", "0,0,10,10"]) == 2 and capsys.readouterr().out == ""


def test_bdd_C13_caja_vacia(tmp_path, capsys):
    # Given una imagen sintética de 100×100
    a = tmp_path / "a.png"; guardar(a, img_sintetica(100, 100))
    # When se ejecuta calidad.py con --caja 200,200,10,10 (fuera de la imagen)
    codigo = main([str(a), "--caja", "200,200,10,10"]); sal = capsys.readouterr()
    # Then el código de salida es 1, no se escribe ninguna fila y stderr tiene un aviso
    assert codigo == 1 and filas_csv(sal.out) == [] and sal.err.strip()


@pytest.mark.parametrize("caja", ["1,2,3", "a,b,c,d", "1,2,3,4,5"])
def test_cli_caja_mal_escrita(tmp_path, caja, capsys):
    a = tmp_path / "a.png"; guardar(a, img_sintetica(30, 30))
    assert main([str(a), "--caja", caja]) == 2 and capsys.readouterr().out == ""


def test_cli_caja_valida(tmp_path, capsys):
    a = tmp_path / "a.png"; guardar(a, img_sintetica(100, 100))
    assert main([str(a), "--caja", "10,20,30,40"]) == 0
    f = filas_csv(capsys.readouterr().out)[0]
    assert (f["x"], f["y"], f["w"], f["h"], f["alto_cara"]) == ("10", "20", "30", "40", "40")


def test_cli_giro_exif(tmp_path, capsys):
    """Punto abierto 3: la lectura tiene que aplicar el giro EXIF (§3.4). JPG de 40×100 con orientación 6 (girar 90°)."""
    from PIL import Image
    ruta = tmp_path / "girada.jpg"; im = Image.fromarray(img_sintetica(40, 100))
    exif = Image.Exif(); exif[0x0112] = 6; im.save(ruta, exif=exif.tobytes())
    assert main([str(ruta)]) == 0
    assert filas_csv(capsys.readouterr().out)[0]["alto_cara"] == "100"   # ya girada: 100 de alto
