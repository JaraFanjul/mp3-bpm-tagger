# MP3 BPM Sorter & Binary ID3 Tagger

[![CI - Lint & Tests](https://github.com/JaraFanjul/mp3-bpm-tagger/actions/workflows/ci.yml/badge.svg)](https://github.com/JaraFanjul/mp3-bpm-tagger/actions/workflows/ci.yml)

Pipeline en Python diseñado para bibliotecas de música electrónica rápida que sincroniza playlists desde Spotify mediante emparejamiento asistido por Machine Learning, detecta el tempo (BPM) mediante análisis DSP y redes neuronales, inyecta el valor en la etiqueta oficial `TBPM` manipulando directamente los bytes del archivo MP3 (conservando carátulas y metadatos previos) y organiza los archivos en carpetas numéricas de BPM.

## Arquitectura del Flujo
1. **Sincronización y descarga (`sync_spotify/spotify_sync.py`):** Consulta tus listas de reproducción en Spotify, localiza el audio equivalente en fuentes públicas, lo convierte a **MP3 320 kbps** con metadatos básicos y lo deposita en `./musica_desordenada`. Registra el progreso incremental en SQLite (`sync_history.db`), aplica hasta 5 reintentos ante cortes de red y anota las pistas pendientes en `canciones_no_descargadas.txt`.
2. **Emparejamiento supervisado por Active Learning (`sync_spotify/ml_matcher.py` y `sync_spotify/train_matcher.py`):** Extrae 10 características por cada candidato de YouTube (similitud textual difusa, ratio de duración para detectar *Extended Mixes*, canales autogenerados `- Topic`, palabras clave y popularidad), permite resolver pistas pendientes desde consola con una tecla y entrena un clasificador **Random Forest** con validación cruzada estratificada.
3. **Detección de BPM y ordenación (`main.py`):** Analiza los archivos de `./musica_desordenada`, calcula el BPM combinando procesamiento de señal clásico y modelos preentrenados, escribe la etiqueta binaria `TBPM` y clasifica cada pista en su carpeta correspondiente.

## Instalación y Uso

1. **Instala las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configura tus credenciales de Spotify** (solo necesario para el descargador):
   - Crea una aplicación en el [Spotify Developer Dashboard](https://developer.spotify.com/dashboard) con `http://127.0.0.1:8888/callback` como *Redirect URI*.
   - Crea un archivo `.env` en la raíz del proyecto:
     ```env
     SPOTIPY_CLIENT_ID=tu_client_id
     SPOTIPY_CLIENT_SECRET=tu_client_secret
     SPOTIPY_REDIRECT_URI=[http://127.0.0.1:8888/callback](http://127.0.0.1:8888/callback)
     ```
3. **Ejecuta el flujo de trabajo:**
   - **Paso 1 (descargar playlists a `./musica_desordenada`):**
     ```bash
     python sync_spotify/spotify_sync.py
     ```
   - **Paso 2 (opcional — rescatar canciones pendientes y entrenar el modelo ML):**
     ```bash
     python sync_spotify/train_matcher.py
     ```
   - **Paso 3 (etiquetar BPM y ordenar carpetas):**
     ```bash
     python main.py
     ```

## Referencias, Algoritmos y Créditos Técnicos
- **Estándar ID3v1 / ID3v2.3:** Implementación propia en Python puro basada en las especificaciones abiertas de [ID3.org](https://id3.org) (Eric Kemp, Michael Mutschler y Martin Nilsson).
- **Análisis DSP (`librosa`):** Basado en el algoritmo de seguimiento de pulso por programación dinámica de Daniel P. W. Ellis (2007) e implementado mediante la librería [librosa](https://librosa.org) (Brian McFee et al., Licencia ISC).
- **Análisis ML de audio (`madmom`):** Basado en las arquitecturas de Redes Neuronales Recurrentes (RNN) y Redes Bayesianas Dinámicas (DBN) desarrolladas por Sebastian Böck et al. en [CPJKU/madmom](https://github.com/CPJKU/madmom) (Licencia BSD-2-Clause).
- **Aprendizaje Supervisado y Validación (`scikit-learn`, `NumPy` & `joblib`):** Clasificador *Random Forest* (basado en Leo Breiman, 2001) y validación cruzada estratificada implementados con [scikit-learn](https://scikit-learn.org) (Pedregosa et al., 2011, Licencia BSD-3-Clause), [NumPy](https://numpy.org) (Harris et al., 2020, Licencia BSD-3-Clause) y [joblib](https://joblib.readthedocs.io) (Licencia BSD-3-Clause).
- **Emparejamiento difuso de metadatos (`difflib`):** Cálculo de similitud de cadenas de la biblioteca estándar de Python (PSF License), basado en el algoritmo de coincidencia de patrones de Ratcliff y Obershelp (1988).
- **Metadatos de Playlists (`Spotipy`):** Extracción incremental mediante la [Spotify Web API](https://developer.spotify.com/documentation/web-api) y el cliente [Spotipy](https://github.com/spotipy-dev/spotipy) (Paul Lamere et al., Licencia MIT).
- **Extracción y transcodificación de audio (`yt-dlp` & `FFmpeg`):** Búsqueda y descarga mediante [yt-dlp](https://github.com/yt-dlp/yt-dlp) (Licencia Unlicense) y conversión a MP3 320 kbps mediante [FFmpeg](https://ffmpeg.org/) (LGPL/GPL) e [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) (Almar Klein, Licencia BSD-2-Clause).
- **Etiquetado inicial y configuración (`Mutagen` & `python-dotenv`):** Escritura de etiquetas ID3 iniciales con [Mutagen](https://github.com/quodlibet/mutagen) (Joe Wreschnig et al., Licencia GPL-2.0) y gestión de entorno con [python-dotenv](https://github.com/theskumar/python-dotenv) (Saurabh Kumar, Licencia BSD-3-Clause).

> **Nota legal y de uso:** Herramienta desarrollada exclusivamente para uso personal, educativo y de catalogación de bibliotecas musicales propias. No redistribuye contenido protegido ni almacena credenciales, cookies de sesión o datos privados en el repositorio, respetando los términos de servicio de cada plataforma y los derechos de autor vigentes.
