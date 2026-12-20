from src.bpm_classifier import classify_track_bpm


def analizar_bpm(
    ruta_audio: str,
    interactive: bool = False,
    can_go_back: bool = False,
    force_review: bool = False,
) -> tuple[int, str]:
    return classify_track_bpm(
        ruta_audio,
        interactive=interactive,
        can_go_back=can_go_back,
        force_review=force_review,
    )


def carpeta_por_bpm(bpm: int, rango: int = 20) -> str:
    inicio = (bpm // rango) * rango
    fin = inicio + rango - 1
    return f"{inicio:03d}-{fin:03d}_BPM"
