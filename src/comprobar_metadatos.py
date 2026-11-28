"""Comprobar metadatos: muestra qué lleva dentro el archivo de la captura, que es lo único que recibe el reconocedor.

La idea es poder demostrar que el archivo no trae ninguna pista de dónde se alteró la imagen: ni EXIF, ni comentarios,
ni bytes sobrantes, ni palabras como «pixelado» o «caja». Solo se leen bytes del archivo ya guardado; no se usa nada de la app.
"""
import hashlib, os, re, struct

NOMBRES = {0xC0: "SOF0 (tamaño y tipo de imagen)", 0xC1: "SOF1", 0xC2: "SOF2 (progresivo)", 0xC4: "DHT (tablas de compresión)", 0xDB: "DQT (tablas de calidad)",
           0xDA: "SOS (datos de la imagen)", 0xDD: "DRI", 0xFE: "COM (comentario)", 0xE0: "APP0 (JFIF, cabecera estándar)", 0xE1: "APP1 (EXIF o XMP)"}
SIN_LONGITUD = set(range(0xD0, 0xD8)) | {0x01, 0xD8, 0xD9}
PALABRAS = [b"desenfoque", b"pixelado", b"tapado", b"ruido", b"colores", b"ovalo", b"rect", b"caja", b"bbox", b"region", b"transform", b"alter", b"margen", b"fuerza", b"bloque"]


def _nombre(m):
    if m in NOMBRES: return NOMBRES[m]
    if 0xE0 <= m <= 0xEF: return "APP%d (datos de una aplicación)" % (m - 0xE0)
    return "marcador 0x%02X" % m


def inspeccionar(ruta):
    """Devuelve un dict con lo que lleva el archivo. Lanza ValueError si no es un JPEG legible."""
    b = open(ruta, "rb").read()
    if b[:2] != b"\xff\xd8": raise ValueError("No es un JPEG.")
    marcadores, i, n, ancho, alto, fin = [], 2, len(b), None, None, None
    while i < n:
        if b[i] != 0xFF: raise ValueError("JPEG dañado en el byte %d." % i)
        while i < n and b[i] == 0xFF: i += 1
        m = b[i]; i += 1
        if m in SIN_LONGITUD:
            if m == 0xD9: fin = i; break
            continue
        (largo,) = struct.unpack(">H", b[i:i + 2]); cuerpo = b[i + 2:i + largo]
        if m in (0xC0, 0xC1, 0xC2): alto, ancho = struct.unpack(">HH", cuerpo[1:5])
        marcadores.append({"marcador": _nombre(m), "bytes": largo + 2, "codigo": m, "inicio": cuerpo[:6]})
        i += largo
        if m == 0xDA:   # datos comprimidos: se avanza hasta el siguiente marcador real (FF distinto de FF00 y de RSTn)
            while i < n - 1 and not (b[i] == 0xFF and b[i + 1] not in (0x00,) + tuple(range(0xD0, 0xD8))): i += 1
    sobrantes = n - fin if fin else 0
    exif = any(g["codigo"] == 0xE1 for g in marcadores); comentario = any(g["codigo"] == 0xFE for g in marcadores)
    otras_app = [g["marcador"] for g in marcadores if 0xE0 <= g["codigo"] <= 0xEF and g["codigo"] not in (0xE0, 0xE1)]
    # las palabras se buscan sin distinguir mayúsculas, en el archivo completo
    bajo = b.lower(); halladas = [p.decode() for p in PALABRAS if p in bajo]
    halladas_serias = halladas
    problemas = []
    if exif: problemas.append("Trae un bloque EXIF/XMP.")
    if comentario: problemas.append("Trae un comentario.")
    if otras_app: problemas.append("Trae datos de aplicación: " + ", ".join(otras_app) + ".")
    if sobrantes: problemas.append("Hay %d bytes después del final de la imagen." % sobrantes)
    if halladas_serias: problemas.append("Aparecen palabras sospechosas: " + ", ".join(halladas_serias) + ".")
    return {"archivo": os.path.basename(ruta), "bytes": n, "sha256": hashlib.sha256(b).hexdigest(), "ancho": ancho, "alto": alto,
            "marcadores": [{"marcador": g["marcador"], "bytes": g["bytes"]} for g in marcadores],
            "exif": exif, "comentario": comentario, "bytes_sobrantes": sobrantes, "palabras_buscadas": [p.decode() for p in PALABRAS],
            "palabras_halladas": halladas_serias, "limpio": not problemas, "problemas": problemas}


if __name__ == "__main__":
    import sys, json
    print(json.dumps(inspeccionar(sys.argv[1]), ensure_ascii=False, indent=1))
