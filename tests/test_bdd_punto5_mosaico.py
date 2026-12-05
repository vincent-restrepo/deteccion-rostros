"""Punto 5 · mosaico (escenarios M0–M4 de especificaciones/punto5-mosaico-calidad.md, más casos de error).
Formato BDD: cada prueba es un escenario Given/When/Then. Imágenes sintéticas con semilla; nada de fotos."""
import hashlib

import numpy as np
import pytest

from conftest import img_sintetica
from ediciones import SEMILLA_MOSAICO, TIPOS, editar, mosaico, pixelar

# Hash de pixelar() en color ANTES de que aceptara gris (medido sobre f468ab9, 2026-12-02).
HASH_PIXELAR_70x90_B16 = "e8bf611d7000787b8fe0b5cef9c7f0a341d1267df8c88817c85d2af9576a9afd"
HASH_PIXELAR_200x200_B7 = "2e892ca04c6690de8b8b9e807423ad9fde112257d4beef0ed8ab599b029d5557"


def bloques(r, b):
    """Lista de los bloques completos b×b de r, como bytes, en orden de lectura."""
    h, w = r.shape[:2]
    return [r[i:i + b, j:j + b].tobytes() for i in range(0, h - h % b, b) for j in range(0, w - w % b, b)]


def test_bdd_M0_pixelar_regresion():
    # Given una imagen sintética en color y su versión en gris
    r = img_sintetica(70, 90, semilla=0); r2 = img_sintetica(200, 200, semilla=1); g = img_sintetica(70, 90, canales=None)
    # When se pixelan
    # Then la de color da el mismo resultado que antes del cambio
    assert hashlib.sha256(pixelar(r, 16).tobytes()).hexdigest() == HASH_PIXELAR_70x90_B16
    assert hashlib.sha256(pixelar(r2, 7).tobytes()).hexdigest() == HASH_PIXELAR_200x200_B7
    # And la de gris no falla y conserva su forma
    pg = pixelar(g, 16)
    assert pg.shape == g.shape and pg.dtype == g.dtype


def test_bdd_M1_mosaico_repetible():
    # Given una imagen sintética de 200×200 y una caja de cara de 100×100
    img = img_sintetica(200, 200, semilla=3); caja = (50, 50, 100, 100)
    a, b = img.copy(), img.copy()
    # When se le aplica el mosaico dos veces con bloque 16
    ra = editar(a, caja, "mosaico", 0.10, 16); rb = editar(b, caja, "mosaico", 0.10, 16)
    # Then las dos salidas son iguales píxel a píxel
    assert ra == rb and np.array_equal(a, b)
    assert not np.array_equal(a, img)


def test_bdd_M2_solo_reordena():
    # Given una región de 64×64 cuyos 16 bloques de 16 px tienen colores distintos
    r = np.zeros((64, 64, 3), np.uint8)
    for k in range(16):
        i, j = divmod(k, 4); r[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16] = (k * 15, 255 - k * 15, (k * 37) % 256)
    # When se le aplica el mosaico con bloque 16
    out = mosaico(r, 16)
    antes, despues = bloques(r, 16), bloques(out, 16)
    # Then la salida tiene los mismos 16 bloques, cada uno una sola vez
    assert sorted(antes) == sorted(despues) and len(set(despues)) == 16
    # And al menos un bloque cambió de lugar
    assert antes != despues
    # (y no se modificó la entrada)
    assert bloques(r, 16) == antes


def test_bdd_M3_region_chica_se_pixela():
    # Given una región de 10×10
    r = img_sintetica(10, 10, semilla=4)
    # When se le aplica el mosaico con bloque 16
    # Then la región queda igual que con el pixelado de bloque 16
    assert np.array_equal(mosaico(r, 16), pixelar(r, 16))


@pytest.mark.parametrize("canales", [3, None])
def test_bdd_M4_tiras_pixeladas(canales):
    # Given una región de 70×70 (4×4 bloques de 16 px y una tira de 6 px); también en gris (§2.3)
    r = img_sintetica(70, 70, canales=canales, semilla=5)
    # When se le aplica el mosaico con bloque 16
    out = mosaico(r, 16)
    # Then la tira de 6 px queda pixelada y no conserva los píxeles originales
    assert np.array_equal(out[:, 64:], pixelar(r[:, 64:], 16))
    assert np.array_equal(out[64:, :64], pixelar(r[64:, :64], 16))
    assert not np.array_equal(out[:, 64:], r[:, 64:]) and not np.array_equal(out[64:, :64], r[64:, :64])
    # And la parte de bloques completos solo se reordenó
    assert sorted(bloques(out[:64, :64], 16)) == sorted(bloques(r[:64, :64], 16))


def test_mosaico_errores_y_contrato():
    r = img_sintetica(32, 32)
    with pytest.raises(ValueError):
        mosaico(r, 0)
    img = img_sintetica(100, 100)
    assert editar(img, (500, 500, 20, 20), "mosaico", 0.10, 16) is None          # región vacía
    assert "mosaico" not in TIPOS and SEMILLA_MOSAICO == 42                        # TIPOS no cambia (§2.2)
    out = mosaico(r, 8); assert out.shape == r.shape and out.dtype == r.dtype


def test_mosaico_region_alineada_a_la_cuadricula():
    img = img_sintetica(200, 200, semilla=6)
    x0, y0, x1, y1 = editar(img, (37, 41, 90, 90), "mosaico", 0.10, 16)
    assert x0 % 16 == 0 and y0 % 16 == 0


def test_mosaico_semilla_distinta_da_otro_orden():
    r = img_sintetica(64, 64, semilla=7)
    assert not np.array_equal(mosaico(r, 16, semilla=42), mosaico(r, 16, semilla=7))
