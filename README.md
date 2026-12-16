# MP3 BPM Sorter & Binary ID3 Tagger

Script en Python que detecta el tempo (BPM) de pistas de música electrónica rápida, inyecta el valor en la etiqueta oficial `TBPM` manipulando directamente los bytes del archivo MP3 (conservando carátulas y metadatos previos) y organiza los archivos en carpetas numéricas de BPM.

## Instalación y Uso
1. `pip install -r requirements.txt`
2. Coloca tus canciones en `./musica_desordenada`
3. Ejecuta `python main.py`
