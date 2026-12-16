import os
import shutil
from src.bpm_sorter import analizar_bpm, carpeta_por_bpm
from src.id3_tagger import actualizar_etiquetas_conservando


def procesar_biblioteca(carpeta_origen: str, carpeta_destino: str, rango_bpm: int = 10, copiar: bool = True):
    os.makedirs(carpeta_destino, exist_ok=True)

    for archivo in os.listdir(carpeta_origen):
        if not archivo.lower().endswith(".mp3"):
            continue

        ruta_origen = os.path.join(carpeta_origen, archivo)
        
        # 1. Analizar BPM
        bpm, motor = analizar_bpm(ruta_origen)
        
        # 2. Crear carpeta numérica (ej. 180-189_BPM)
        nombre_carpeta = carpeta_por_bpm(bpm, rango=rango_bpm)
        ruta_subcarpeta = os.path.join(carpeta_destino, nombre_carpeta)
        os.makedirs(ruta_subcarpeta, exist_ok=True)
        
        ruta_final = os.path.join(ruta_subcarpeta, archivo)
        if copiar:
            shutil.copy2(ruta_origen, ruta_final)
        else:
            shutil.move(ruta_origen, ruta_final)

        # 3. Conservar metadatos/carátula originales y escribir únicamente el TBPM nuevo
        actualizar_etiquetas_conservando(ruta_final, {"bpm": str(bpm)})

        print(f"[{bpm} BPM | {motor}] -> {nombre_carpeta}/{archivo}")


if __name__ == "__main__":
    ORIGEN = "./musica_desordenada"
    DESTINO = "./musica_ordenada"
    
    procesar_biblioteca(ORIGEN, DESTINO, rango_bpm=10, copiar=True)
