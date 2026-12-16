import os
import struct


def _entero_a_synchsafe(valor: int) -> bytes:
    return bytes([
        (valor >> 21) & 0x7F,
        (valor >> 14) & 0x7F,
        (valor >> 7) & 0x7F,
        valor & 0x7F,
    ])


def _synchsafe_a_entero(b: bytes) -> int:
    return (b[0] << 21) | (b[1] << 14) | (b[2] << 7) | b[3]


def _decodificar_texto_frame(datos_frame: bytes) -> str:
    """Extrae texto limpio de un frame ID3v2 respetando su byte de codificación."""
    if not datos_frame:
        return ""
    codificacion = datos_frame[0]
    cuerpo = datos_frame[1:]
    try:
        if codificacion == 0:
            return cuerpo.decode("latin-1").rstrip("\x00")
        elif codificacion == 1:
            return cuerpo.decode("utf-16").rstrip("\x00")
        elif codificacion == 2:
            return cuerpo.decode("utf-16-be").rstrip("\x00")
        elif codificacion == 3:
            return cuerpo.decode("utf-8").rstrip("\x00")
    except Exception:
        pass
    return ""


def _crear_frame_texto_v23(frame_id: str, texto: str) -> bytes:
    contenido = b"\x01" + str(texto).encode("utf-16")
    cabecera = frame_id.encode("ascii") + struct.pack(">I", len(contenido)) + b"\x00\x00"
    return cabecera + contenido


def _crear_frame_caratula_v23(ruta_imagen: str) -> bytes:
    mime = b"image/png\x00" if ruta_imagen.lower().endswith(".png") else b"image/jpeg\x00"
    with open(ruta_imagen, "rb") as f:
        datos_img = f.read()
    contenido = b"\x00" + mime + b"\x03\x00" + datos_img
    cabecera = b"APIC" + struct.pack(">I", len(contenido)) + b"\x00\x00"
    return cabecera + contenido


def _crear_id3v1(titulo="", artista="", album="", anio="", comentario="", track=0, genero=255) -> bytes:
    def ajustar(texto: str, longitud: int) -> bytes:
        return texto.encode("latin-1", errors="replace")[:longitud].ljust(longitud, b"\x00")

    b_comentario = ajustar(comentario, 28) + b"\x00" + bytes([track & 0xFF])
    return (
        b"TAG"
        + ajustar(titulo, 30)
        + ajustar(artista, 30)
        + ajustar(album, 30)
        + ajustar(str(anio), 4)
        + b_comentario
        + bytes([genero & 0xFF])
    )


def _extraer_frames_v2_existentes(datos_audio: bytes) -> tuple[dict, bytes]:
    """
    Lee la cabecera ID3v2 existente, devuelve un diccionario con los frames crudos
    (incluyendo carátulas APIC) y el audio limpio sin cabecera.
    """
    frames_conservados = {}
    if not datos_audio.startswith(b"ID3"):
        return frames_conservados, datos_audio

    version_mayor = datos_audio[3]
    tamano_total = _synchsafe_a_entero(datos_audio[6:10])
    bloque_v2 = datos_audio[10 : 10 + tamano_total]
    audio_limpio = datos_audio[10 + tamano_total :]

    pos = 0
    while pos + 10 <= len(bloque_v2):
        frame_id = bloque_v2[pos : pos + 4].decode("ascii", errors="ignore")
        if not frame_id or frame_id == "\x00\x00\x00\x00" or not frame_id.isalnum():
            break  # Llegamos al padding nulo

        raw_size = bloque_v2[pos + 4 : pos + 8]
        # En ID3v2.4 el tamaño del frame es synchsafe; en v2.3 es entero normal
        if version_mayor == 4:
            frame_size = _synchsafe_a_entero(raw_size)
        else:
            frame_size = struct.unpack(">I", raw_size)[0]

        flags = bloque_v2[pos + 8 : pos + 10]
        contenido = bloque_v2[pos + 10 : pos + 10 + frame_size]

        # Guardamos el frame reconstruido en formato ID3v2.3
        frame_v23 = frame_id.encode("ascii") + struct.pack(">I", len(contenido)) + flags + contenido
        frames_conservados[frame_id] = frame_v23

        pos += 10 + frame_size

    return frames_conservados, audio_limpio


def actualizar_etiquetas_conservando(ruta_mp3: str, nuevos_metadatos: dict, ruta_caratula: str = None):
    """
    Lee el MP3, conserva todas sus etiquetas y carátula originales,
    añade/actualiza los nuevos metadatos (ej. TBPM) y guarda el archivo.
    """
    with open(ruta_mp3, "rb") as f:
        datos_archivo = f.read()

    # 1. Extraer frames ID3v2 existentes (conservar artista, álbum, carátula, etc.)
    frames_dict, datos_audio = _extraer_frames_v2_existentes(datos_archivo)

    # 2. Extraer y limpiar bloque ID3v1 previo al final del archivo
    v1_previo = b""
    if len(datos_audio) >= 128 and datos_audio[-128:-125] == b"TAG":
        v1_previo = datos_audio[-128:]
        datos_audio = datos_audio[:-128]

    mapa_frames = {
        "titulo": "TIT2",
        "artista": "TPE1",
        "album": "TALB",
        "anio": "TYER",
        "genero": "TCON",
        "bpm": "TBPM",
    }

    # 3. Sobrescribir o añadir solo los campos nuevos que se hayan pasado
    for clave, frame_id in mapa_frames.items():
        if nuevos_metadatos.get(clave):
            frames_dict[frame_id] = _crear_frame_texto_v23(frame_id, str(nuevos_metadatos[clave]))

    if ruta_caratula and os.path.exists(ruta_caratula):
        frames_dict["APIC"] = _crear_frame_caratula_v23(ruta_caratula)

    # 4. Ensamblar todos los frames ID3v2.3
    frames_binarios = b"".join(frames_dict.values())
    cabecera_v2 = b"ID3\x03\x00\x00" + _entero_a_synchsafe(len(frames_binarios))

    # 5. Conservar ID3v1 si ya existía, o crearlo con los textos actuales
    if v1_previo:
        bloque_v1 = v1_previo
    else:
        titulo = _decodificar_texto_frame(frames_dict.get("TIT2", b"")[10:])
        artista = _decodificar_texto_frame(frames_dict.get("TPE1", b"")[10:])
        album = _decodificar_texto_frame(frames_dict.get("TALB", b"")[10:])
        anio = _decodificar_texto_frame(frames_dict.get("TYER", b"")[10:])
        bloque_v1 = _crear_id3v1(titulo=titulo, artista=artista, album=album, anio=anio)

    with open(ruta_mp3, "wb") as f:
        f.write(cabecera_v2 + frames_binarios + datos_audio + bloque_v1)
