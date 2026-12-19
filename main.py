import argparse
import os
import shutil

from src.bpm_sorter import analizar_bpm, carpeta_por_bpm
from src.id3_tagger import actualizar_etiquetas_conservando


def procesar_biblioteca(
    carpeta_origen: str,
    carpeta_destino: str,
    rango_bpm: int = 20,
    copiar: bool = True,
    interactive: bool = True,
) -> None:
    os.makedirs(carpeta_destino, exist_ok=True)

    for archivo in os.listdir(carpeta_origen):
        if not archivo.lower().endswith(".mp3"):
            continue

        ruta_origen = os.path.join(carpeta_origen, archivo)
        bpm, motor = analizar_bpm(ruta_origen, interactive=interactive)

        nombre_carpeta = carpeta_por_bpm(bpm, rango=rango_bpm)
        ruta_subcarpeta = os.path.join(carpeta_destino, nombre_carpeta)
        os.makedirs(ruta_subcarpeta, exist_ok=True)

        ruta_final = os.path.join(ruta_subcarpeta, archivo)
        if copiar:
            shutil.copy2(ruta_origen, ruta_final)
        else:
            shutil.move(ruta_origen, ruta_final)

        actualizar_etiquetas_conservando(ruta_final, {"bpm": str(bpm)})
        print(f"[{bpm} BPM | {motor}] -> {nombre_carpeta}/{archivo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clasificador y etiquetador inteligente de BPM")
    parser.add_argument("--auto", action="store_true", help="Desactiva la confirmación manual en pistas dudosas")
    parser.add_argument("--rango", type=int, default=20, help="Amplitud en BPM de cada carpeta (por defecto 20)")
    args = parser.parse_args()

    ORIGEN = "./musica_desordenada"
    DESTINO = "./musica_ordenada"
    procesar_biblioteca(ORIGEN, DESTINO, rango_bpm=args.rango, copiar=True, interactive=not args.auto)
