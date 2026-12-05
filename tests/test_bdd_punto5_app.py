"""Punto 5 · app (escenarios M5, M6 y C7–C11 de especificaciones/punto5-mosaico-calidad.md, más opciones de arranque).
Adaptación declarada (§5): el servidor se levanta en 127.0.0.1, puerto 0, sin cámara ni hilo de video; el hilo de detección no
se corre (bucle infinito que necesita los modelos): se llaman las funciones que usa, lista_calidad() y publicar_vuelta()."""
import copy, json, threading, urllib.request
from http.server import ThreadingHTTPServer

import pytest

import app_blur
from conftest import cara_sintetica


@pytest.fixture(autouse=True)
def estado_limpio():
    """Guarda y restaura el estado global de la app entre pruebas."""
    guardado = copy.deepcopy(app_blur.ESTADO), app_blur.CALIDAD, app_blur.REGISTRO, app_blur.REVISOR_EXPERIMENTAL
    yield
    if app_blur.REGISTRO is not None: app_blur.REGISTRO.cerrar()
    app_blur.ESTADO.clear(); app_blur.ESTADO.update(guardado[0])
    app_blur.CALIDAD, app_blur.REGISTRO, app_blur.REVISOR_EXPERIMENTAL = guardado[1:]


@pytest.fixture
def servidor():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app_blur.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def get(ruta):
        with urllib.request.urlopen(base + ruta, timeout=5) as r: return json.loads(r.read())

    def post(ruta, datos):
        req = urllib.request.Request(base + ruta, data=json.dumps(datos).encode(), method="POST")
        with urllib.request.urlopen(req, timeout=5) as r: return json.loads(r.read())

    yield get, post
    srv.shutdown(); srv.server_close()


def arrancar(*args):
    app_blur.configurar(app_blur.opciones(list(args)))


def pista(caja, confirmada=True, sin_ver=0):
    p = app_blur.Pista(caja); p.confirmada = confirmada; p.sin_ver = sin_ver
    return p


def gris_con_cara():
    import numpy as np
    g = np.full((240, 320), 90, np.uint8); c = cara_sintetica(96); g[60:60 + c.shape[0], 100:100 + c.shape[1]] = c
    return g, (100, 60, c.shape[1], c.shape[0])


def test_bdd_M5_app_acepta_mosaico(servidor):
    get, post = servidor
    # Given la app en marcha con el modo «desenfoque»
    post("/estado", {"modo": "desenfoque"})
    # When se envía POST /estado con {"modo": "mosaico", "bloque": 24}
    r = post("/estado", {"modo": "mosaico", "bloque": 24})
    # Then la respuesta es {"ok": true} / And GET /estado muestra "modo": "mosaico" y "bloque": 24
    e = get("/estado")
    assert r == {"ok": True} and e["modo"] == "mosaico" and e["bloque"] == 24


def test_bdd_M6_semilla_no_se_cambia(servidor):
    get, post = servidor
    # Given la app en marcha / When se envía POST /estado con {"modo": "mosaico", "semilla": 7}
    r = post("/estado", {"modo": "mosaico", "semilla": 7})
    # Then la respuesta es {"ok": true} / And GET /estado no tiene ninguna clave semilla
    assert r == {"ok": True} and "semilla" not in get("/estado")


def test_aplicar_mosaico_va_en_rectangulo(monkeypatch):
    llamadas = []
    monkeypatch.setattr(app_blur, "editar", lambda img, caja, modo, margen, *a: llamadas.append((modo, margen, a[3])))
    app_blur.aplicar(None, [(0, 0, 50, 50)], "mosaico", 16)
    assert llamadas == [("mosaico", app_blur.MARGEN_RECT, "rect")]


def test_bdd_C7_calidad_apagada(servidor, tmp_path, monkeypatch):
    get, _ = servidor; monkeypatch.chdir(tmp_path)
    # Given la app arrancada con --sin-calidad (y aunque pidan registro: gana --sin-calidad)
    arrancar("--sin-calidad", "--registro-calidad", "calidad.csv")
    g, caja = gris_con_cara()
    cal = app_blur.lista_calidad([pista(caja)], g) if app_blur.CALIDAD else []   # como hace el hilo
    app_blur.publicar_vuelta(1, cal)
    # When se consulta GET /estado
    e = get("/estado")
    # Then "calidad" es [] y "calidad_activa" es false / And no se crea el archivo de registro
    assert e["calidad"] == [] and e["calidad_activa"] is False
    assert app_blur.REGISTRO is None and not list(tmp_path.glob("*.csv"))


def test_bdd_C8_sin_registro_no_escribe(servidor, tmp_path, monkeypatch):
    get, _ = servidor; monkeypatch.chdir(tmp_path)
    # Given la app arrancada sin opciones de calidad, en un directorio de trabajo vacío
    arrancar()
    # When el hilo de detección mide una cara sintética
    g, caja = gris_con_cara()
    app_blur.publicar_vuelta(1, app_blur.lista_calidad([pista(caja)], g))
    # Then GET /estado trae una medición en "calidad" y "calidad_activa" es true
    e = get("/estado")
    assert len(e["calidad"]) == 1 and e["calidad"][0]["caja"] == list(caja) and e["calidad_activa"] is True
    # And no se crea ningún archivo .csv
    assert not list(tmp_path.rglob("*.csv"))


def test_registro_de_la_app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    arrancar("--registro-calidad", "salidas_demo/calidad.csv")
    g, caja = gris_con_cara()
    app_blur.publicar_vuelta(7, app_blur.lista_calidad([pista(caja)], g)); app_blur.cerrar_registro()
    lineas = (tmp_path / "salidas_demo" / "calidad.csv").read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 2 and lineas[1].split(",")[1:8] == ["app", "7", "0", *map(str, caja)]


def test_bdd_C9_retenida_no_se_mide():
    # Given una pista confirmada que en esta vuelta no se vio (sin_ver = 1)
    g, caja = gris_con_cara()
    # When se arma la lista de calidad de la vuelta / Then esa caja no aparece
    assert app_blur.lista_calidad([pista(caja, sin_ver=1)], g) == []


def test_bdd_C10_sin_confirmar_no_se_mide():
    # Given una pista vista en esta vuelta que todavía no está confirmada
    g, caja = gris_con_cara()
    # When se arma la lista de calidad de la vuelta / Then esa caja no aparece
    assert app_blur.lista_calidad([pista(caja, confirmada=False)], g) == []


def test_bdd_C11_solapadas_una_medicion():
    # Given dos pistas confirmadas y vistas cuyas cajas se solapan lo bastante para que unir() las junte
    g, (x, y, w, h) = gris_con_cara()
    a, b = (x, y, w, h), (x + 4, y + 4, w, h)
    assert len(app_blur.unir([a, b])) == 1
    # When se arma la lista de calidad de la vuelta
    cal = app_blur.lista_calidad([pista(a), pista(b)], g)
    # Then "calidad" tiene una sola entrada, con la caja unida
    assert len(cal) == 1 and cal[0]["caja"] == [x, y, w + 4, h + 4]


def test_opciones_de_main_se_conservan():
    arrancar("--revisor-experimental"); assert app_blur.REVISOR_EXPERIMENTAL is True
    arrancar(); assert app_blur.REVISOR_EXPERIMENTAL is False
    a = app_blur.opciones(["--fuente", "x.mp4", "--puerto", "9000", "--detector", "haar", "--umbral", "0.2"])
    assert (a.fuente, a.puerto, a.detector, a.umbral) == ("x.mp4", 9000, "haar", 0.2)


def test_pagina_ofrece_mosaico_y_panel(servidor):
    pag = app_blur.PAGINA
    assert 'value="mosaico"' in pag and 'id="cal"' in pag and "panelCalidad(e)" in pag
    # el panel se rellena antes del aviso de cámara (que corta con return)
    assert pag.index("panelCalidad(e);") < pag.index("if(e.camara!=='ok')")
