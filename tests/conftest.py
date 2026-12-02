"""Ayudas comunes de las pruebas. Solo imágenes sintéticas generadas con semilla: nunca fotos de personas (AGENTS.md §2)."""
import os, sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


def img_sintetica(h, w, canales=3, semilla=0):
    """Ruido uniforme reproducible (uint8). canales=None da una imagen en gris de 2 dimensiones."""
    forma = (h, w) if canales is None else (h, w, canales)
    return np.random.RandomState(semilla).randint(0, 256, forma).astype(np.uint8)


def cara_sintetica(alto, fondo=128):
    """«Cara» de dibujo con bordes marcados, dibujada DIRECTAMENTE a `alto` px (coordenadas escaladas y antialias),
    sin redimensionar: así dos tamaños son dos dibujos de la misma figura y no una reducción de la otra."""
    s = alto / 96.0; ancho = int(round(80 * s))
    g = np.full((alto, ancho), fondo, np.uint8)
    p = lambda x, y: (int(round(x * s)), int(round(y * s)))
    cv2.ellipse(g, p(40, 48), (int(round(36 * s)), int(round(44 * s))), 0, 0, 360, 200, -1, cv2.LINE_AA)   # cara
    cv2.ellipse(g, p(26, 38), (int(round(8 * s)), int(round(4 * s))), 0, 0, 360, 30, -1, cv2.LINE_AA)    # ojos
    cv2.ellipse(g, p(54, 38), (int(round(8 * s)), int(round(4 * s))), 0, 0, 360, 30, -1, cv2.LINE_AA)
    cv2.line(g, p(40, 42), p(40, 60), 60, max(1, int(round(3 * s))), cv2.LINE_AA)                         # nariz
    cv2.rectangle(g, p(26, 70), p(54, 76), 40, -1, cv2.LINE_AA)                                          # boca
    return g


@pytest.fixture
def sintetica():
    return img_sintetica


@pytest.fixture
def cara():
    return cara_sintetica
