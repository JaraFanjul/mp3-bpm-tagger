import librosa
import numpy as np

try:
    import madmom
    ML_DISPONIBLE = True
except ImportError:
    ML_DISPONIBLE = False


def detectar_bpm_dsp(ruta_audio: str, bpm_min: int = 155, bpm_max: int = 600) -> int:
    y, sr = librosa.load(ruta_audio, offset=30.0, duration=45.0)
    hop = 256
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)

    tempo, _ = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop,
        start_bpm=220.0,
        tightness=100,
    )

    bpm = float(tempo[0]) if isinstance(tempo, np.ndarray) else float(tempo)

    while bpm < bpm_min:
        bpm *= 2
    while bpm > bpm_max:
        bpm /= 2

    return round(bpm)


def detectar_bpm_ml(ruta_audio: str, bpm_min: int = 155, bpm_max: int = 280) -> int:
    proc = madmom.features.beats.RNNBeatProcessor()
    activaciones = proc(ruta_audio)

    tempo_proc = madmom.features.tempo.TempoEstimationProcessor(
        fps=100,
        min_bpm=bpm_min,
        max_bpm=bpm_max,
    )
    tempos = tempo_proc(activaciones)
    return round(float(tempos[0][0]))


def analizar_bpm(ruta_audio: str) -> tuple[int, str]:
    bpm_dsp = detectar_bpm_dsp(ruta_audio)

    if bpm_dsp >= 260 or not ML_DISPONIBLE:
        return bpm_dsp, "DSP"

    bpm_ml = detectar_bpm_ml(ruta_audio)
    return bpm_ml, "ML"


def carpeta_por_bpm(bpm: int, rango: int = 10) -> str:
    inicio = (bpm // rango) * rango
    fin = inicio + rango - 1
    return f"{inicio:03d}-{fin:03d}_BPM"
