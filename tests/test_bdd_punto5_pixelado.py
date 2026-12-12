"""Pixelado: prueba de regresión (escenario M0 de especificaciones/punto5-mosaico-calidad.md).
Formato BDD: cada prueba es un escenario Given/When/Then. Imágenes sintéticas con semilla; nada de fotos."""
import hashlib

from conftest import img_sintetica
from ediciones import TIPOS, pixelar

HASH_PIXELAR_70x90_B16 = "e8bf611d7000787b8fe0b5cef9c7f0a341d1267df8c88817c85d2af9576a9afd"
HASH_PIXELAR_200x200_B7 = "2e892ca04c6690de8b8b9e807423ad9fde112257d4beef0ed8ab599b029d5557"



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



def test_tipos_no_incluyen_mosaico():
    assert "mosaico" not in TIPOS
