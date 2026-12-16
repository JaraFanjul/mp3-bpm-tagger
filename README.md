# MP3 BPM Sorter & Binary ID3 Tagger

Script en Python que detecta el tempo (BPM) de pistas de música electrónica rápida, inyecta el valor en la etiqueta oficial `TBPM` manipulando directamente los bytes del archivo MP3 (conservando carátulas y metadatos previos) y organiza los archivos en carpetas numéricas de BPM.

## Referencias y Créditos Técnicos
* **Estándar ID3v1 / ID3v2.3:** Implementación propia en Python puro basada en las especificaciones abiertas de [ID3.org](https://id3.org) (Eric Kemp, Michael Mutschler y Martin Nilsson).
* **Análisis DSP (`librosa`):** Basado en el algoritmo de seguimiento de pulso por programación dinámica de Daniel P. W. Ellis (2007) e implementado mediante la librería [librosa](https://librosa.org) (Brian McFee et al.).
* **Análisis ML (`madmom`):** Basado en las arquitecturas de Redes Neuronales Recurrentes (RNN) y Redes Bayesianas Dinámicas (DBN) desarrolladas por Sebastian Böck et al. en [CPJKU/madmom](https://github.com).


## Instalación y Uso
1. `pip install -r requirements.txt`
2. Coloca tus canciones en `./musica_desordenada`
3. Ejecuta `python main.py`
