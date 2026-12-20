import argparse
import os
import shutil

from src.bpm_classifier import delete_bpm_feedback, get_last_feedback_filename
from src.bpm_sorter import analizar_bpm, carpeta_por_bpm
from src.id3_tagger import actualizar_etiquetas_conservando


def _colocar_archivo(
    ruta_origen: str,
    carpeta_destino: str,
    archivo: str,
    bpm: int,
    rango_bpm: int,
    copiar: bool,
) -> str:
    nombre_carpeta = carpeta_por_bpm(bpm, rango=rango_bpm)
    ruta_subcarpeta = os.path.join(carpeta_destino, nombre_carpeta)
    os.makedirs(ruta_subcarpeta, exist_ok=True)

    ruta_final = os.path.join(ruta_subcarpeta, archivo)
    if copiar:
        shutil.copy2(ruta_origen, ruta_final)
    else:
        shutil.move(ruta_origen, ruta_final)

    actualizar_etiquetas_conservando(ruta_final, {"bpm": str(bpm)})
    return ruta_final


def _eliminar_copia_previa(ruta_previa: str) -> None:
    if os.path.exists(ruta_previa):
        os.remove(ruta_previa)
        carpeta = os.path.dirname(ruta_previa)
        if os.path.isdir(carpeta) and not os.listdir(carpeta):
            os.rmdir(carpeta)


def corregir_ultima_cancion(
    carpeta_origen: str,
    carpeta_destino: str,
    rango_bpm: int = 20,
    copiar: bool = True,
) -> None:
    ultimo_archivo = get_last_feedback_filename()
    if not ultimo_archivo:
        print("No hay ninguna canción registrada todavía en bpm_training_data.")
        return

    ruta_origen = os.path.join(carpeta_origen, ultimo_archivo)
    if not os.path.exists(ruta_origen):
        print(f"No se encontró el archivo original: {ruta_origen}")
        return

    # Eliminar copia previa en cualquier subcarpeta de musica_ordenada
    if os.path.isdir(carpeta_destino):
        for sub in os.listdir(carpeta_destino):
            posible = os.path.join(carpeta_destino, sub, ultimo_archivo)
            _eliminar_copia_previa(posible)

    delete_bpm_feedback(ultimo_archivo)
    bpm, motor = analizar_bpm(ruta_origen, interactive=True, force_review=True)
    ruta_final = _colocar_archivo(
        ruta_origen, carpeta_destino, ultimo_archivo, bpm, rango_bpm, copiar
    )
    nombre_carpeta = os.path.basename(os.path.dirname(ruta_final))
    print(f"[Corregida -> {bpm} BPM | {motor}] -> {nombre_carpeta}/{ultimo_archivo}")


def procesar_biblioteca(
    carpeta_origen: str,
    carpeta_destino: str,
    rango_bpm: int = 20,
    copiar: bool = True,
    interactive: bool = True,
) -> None:
    os.makedirs(carpeta_destino, exist_ok=True)
    archivos = sorted(f for f in os.listdir(carpeta_origen) if f.lower().endswith(".mp3"))
    historial: list[dict[str, str]] = []
    idx = 0
    forzar_revision = False

    while idx < len(archivos):
        archivo = archivos[idx]
        ruta_origen = os.path.join(carpeta_origen, archivo)

        bpm, motor = analizar_bpm(
            ruta_origen,
            interactive=interactive,
            can_go_back=len(historial) > 0,
            force_review=forzar_revision,
        )
        forzar_revision = False

        if bpm == -1 and motor == "BACK" and historial:
            prev = historial.pop()
            if copiar:
                _eliminar_copia_previa(prev["ruta_final"])
            else:
                shutil.move(prev["ruta_final"], prev["ruta_origen"])
            delete_bpm_feedback(prev["archivo"])
            print(f"  [Anterior] Reabriendo: {prev['archivo']}")
            idx -= 1
            forzar_revision = True
            continue

        ruta_final = _colocar_archivo(
            ruta_origen, carpeta_destino, archivo, bpm, rango_bpm, copiar
        )
        nombre_carpeta = os.path.basename(os.path.dirname(ruta_final))
        print(f"[{bpm} BPM | {motor}] -> {nombre_carpeta}/{archivo}")

        historial.append(
            {"archivo": archivo, "ruta_origen": ruta_origen, "ruta_final": ruta_final}
        )
        idx += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clasificador y etiquetador inteligente de BPM")
    parser.add_argument(
        "--auto", action="store_true", help="Desactiva la confirmación manual en pistas dudosas"
    )
    parser.add_argument(
        "--rango", type=int, default=20, help="Amplitud en BPM de cada carpeta (por defecto 20)"
    )
    parser.add_argument(
        "--corregir-ultima",
        action="store_true",
        help="Reabre y corrige la última canción guardada en el entrenamiento supervisado",
    )
    args = parser.parse_args()

    ORIGEN = "./musica_desordenada"
    DESTINO = "./musica_ordenada"
    if args.corregir_ultima:
        corregir_ultima_cancion(ORIGEN, DESTINO, rango_bpm=args.rango, copiar=True)
    else:
        procesar_biblioteca(
            ORIGEN, DESTINO, rango_bpm=args.rango, copiar=True, interactive=not args.auto
        )
