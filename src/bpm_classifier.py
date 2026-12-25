"""
Motor híbrido de detección de BPM con Deep Audio Scene Conditioning (AST),
descomposición percusiva sub-banda (HPSS) y meta-clasificador con Active Learning.
"""

import json
import math
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

DB_PATH = Path("sync_spotify/sync_history.db")
MODEL_PATH = Path("src/bpm_meta_model.joblib")
AST_MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
CONFIDENCE_THRESHOLD = 0.85

FEATURE_NAMES = [
    "ast_electronic_kick",
    "ast_clapping_perc",
    "ast_acoustic_vocal",
    "ast_hiphop_rock",
    "sub_clap_energy_ratio",
    "percussive_energy_ratio",
    "pulse_clarity",
    "candidate_bpm",
    "dist_subbass_bpm",
    "dist_midhigh_bpm",
    "dist_fullband_bpm",
    "octave_multiplier",
]

_AST_CACHE: dict[str, Any] = {"loaded": False, "extractor": None, "model": None}


def init_bpm_tables(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS bpm_training_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT,
                candidate_bpm REAL NOT NULL,
                features_json TEXT NOT NULL,
                label INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def _get_ast_components() -> tuple[Any, Any] | tuple[None, None]:
    if _AST_CACHE["loaded"]:
        return _AST_CACHE["extractor"], _AST_CACHE["model"]
    _AST_CACHE["loaded"] = True
    try:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        extractor = AutoFeatureExtractor.from_pretrained(AST_MODEL_ID)
        model = AutoModelForAudioClassification.from_pretrained(AST_MODEL_ID)
        model.eval()
        _AST_CACHE["extractor"] = extractor
        _AST_CACHE["model"] = model
        return extractor, model
    except Exception:
        return None, None


def _spectral_scene_fallback(y: np.ndarray, sr: int) -> dict[str, float]:
    """Estimación acústica espectral cuando AST no está cargado."""
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    total_e = float(np.mean(S**2)) + 1e-9

    sub_e = float(np.mean(S[(freqs >= 20) & (freqs <= 130)] ** 2))
    mid_e = float(np.mean(S[(freqs >= 1000) & (freqs <= 4500)] ** 2))
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=S)))

    sub_share = min(1.0, (sub_e / total_e) * 0.45)
    clap_share = min(1.0, (mid_e / (sub_e + mid_e + 1e-9)) * 1.15)
    acoustic_share = float(np.clip(1.0 - flatness * 8.0 - sub_share * 0.5, 0.05, 0.95))

    return {
        "ast_electronic_kick": round(float(np.clip(sub_share, 0.02, 0.98)), 4),
        "ast_clapping_perc": round(float(np.clip(clap_share, 0.02, 0.98)), 4),
        "ast_acoustic_vocal": round(acoustic_share, 4),
        "ast_hiphop_rock": round(float(np.clip(0.5 * (1.0 - abs(sub_share - 0.4)), 0.05, 0.90)), 4),
    }


def extract_deep_acoustic_scene(y: np.ndarray, sr: int = 22050) -> dict[str, float]:
    """Extrae probabilidades de escena acústica mediante AST preentrenado en AudioSet-527."""
    extractor, model = _get_ast_components()
    if extractor is None or model is None:
        return _spectral_scene_fallback(y, sr)

    try:
        import torch

        y_16k = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        max_samples = 16000 * 15
        if len(y_16k) > max_samples:
            start = (len(y_16k) - max_samples) // 2
            y_16k = y_16k[start : start + max_samples]

        inputs = extractor(y_16k, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits[0]
            probs = torch.sigmoid(logits).cpu().numpy()

        id2label = model.config.id2label
        groups = {
            "ast_electronic_kick": (
                "electronic dance music", "techno", "trance", "house music",
                "drum and bass", "bass drum", "synthesizer", "dubstep", "electro",
            ),
            "ast_clapping_perc": (
                "hand clapping", "clapping", "applause", "percussion",
                "tambourine", "castanets", "bongo", "conga",
            ),
            "ast_acoustic_vocal": (
                "flamenco", "salsa", "acoustic guitar", "folk music",
                "singing", "choir", "guitar", "latin",
            ),
            "ast_hiphop_rock": (
                "hip hop", "rapping", "rock music", "drum kit",
                "snare drum", "punk rock", "heavy metal",
            ),
        }

        result: dict[str, float] = {}
        for key, keywords in groups.items():
            matched = [
                float(probs[idx])
                for idx, lbl in id2label.items()
                if any(kw in lbl.lower() for kw in keywords)
            ]
            score = max(matched) if matched else 0.05
            result[key] = round(float(np.clip(score, 0.01, 0.99)), 4)
        return result
    except Exception:
        return _spectral_scene_fallback(y, sr)


def extract_multiband_rhythm(
    y: np.ndarray,
    sr: int = 22050,
    ruta_audio: str | None = None,
) -> dict[str, Any]:
    """Separa componente percusiva (HPSS) y extrae envolventes en subgraves y banda de palmas."""
    hop = 256
    _, y_perc = librosa.effects.hpss(y, margin=(1.0, 2.5))

    total_energy = float(np.sum(y**2)) + 1e-9
    perc_energy = float(np.sum(y_perc**2))
    percussive_ratio = float(np.clip(perc_energy / total_energy, 0.0, 1.0))

    S = np.abs(librosa.stft(y_perc, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    sub_mask = (freqs >= 20) & (freqs <= 130)
    clap_mask = (freqs >= 1000) & (freqs <= 4500)

    sub_power = S[sub_mask] ** 2
    clap_power = S[clap_mask] ** 2

    sub_energy = float(np.mean(sub_power)) if sub_power.size else 1e-9
    clap_energy = float(np.mean(clap_power)) if clap_power.size else 1e-9
    sub_clap_ratio = float(math.log1p(sub_energy / (clap_energy + 1e-9)))

    env_sub = librosa.onset.onset_strength(
        S=librosa.power_to_db(sub_power + 1e-10), sr=sr, hop_length=hop
    )
    env_mid = librosa.onset.onset_strength(
        S=librosa.power_to_db(clap_power + 1e-10), sr=sr, hop_length=hop
    )
    env_full = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=hop)

    def _track_env(env: np.ndarray) -> float:
        tempo, _ = librosa.beat.beat_track(
            onset_envelope=env, sr=sr, hop_length=hop, start_bpm=120.0, tightness=100
        )
        val = float(tempo[0]) if isinstance(tempo, np.ndarray) else float(tempo)
        return val if val > 0 else 120.0

    bpm_sub = _track_env(env_sub)
    bpm_mid = _track_env(env_mid)
    bpm_full = _track_env(env_full)

    ac = librosa.autocorrelate(env_full - np.mean(env_full), max_size=sr // hop * 2)
    if ac.size > 10 and ac[0] > 0:
        ac_norm = ac / ac[0]
        min_lag = max(1, int((60.0 / 210.0) * (sr / hop)))
        max_lag = min(len(ac_norm) - 1, int((60.0 / 60.0) * (sr / hop)))
        pulse_clarity = float(np.clip(np.max(ac_norm[min_lag : max_lag + 1]), 0.0, 1.0))
    else:
        pulse_clarity = 0.5

    bpm_madmom: float | None = None
    if ruta_audio:
        try:
            import madmom

            proc = madmom.features.beats.RNNBeatProcessor()
            act = proc(ruta_audio)
            t_proc = madmom.features.tempo.TempoEstimationProcessor(fps=100, min_bpm=60, max_bpm=215)
            tempos = t_proc(act)
            if len(tempos) > 0:
                bpm_madmom = float(tempos[0][0])
        except Exception:
            bpm_madmom = None

    return {
        "bpm_sub": bpm_sub,
        "bpm_mid": bpm_mid,
        "bpm_full": bpm_full,
        "bpm_madmom": bpm_madmom,
        "sub_clap_energy_ratio": round(sub_clap_ratio, 4),
        "percussive_energy_ratio": round(percussive_ratio, 4),
        "pulse_clarity": round(pulse_clarity, 4),
    }


def _build_hypothesis_features(
    cand_bpm: float,
    mult: float,
    scene: dict[str, float],
    rhythm: dict[str, Any],
) -> dict[str, float]:
    return {
        "ast_electronic_kick": scene["ast_electronic_kick"],
        "ast_clapping_perc": scene["ast_clapping_perc"],
        "ast_acoustic_vocal": scene["ast_acoustic_vocal"],
        "ast_hiphop_rock": scene["ast_hiphop_rock"],
        "sub_clap_energy_ratio": rhythm["sub_clap_energy_ratio"],
        "percussive_energy_ratio": rhythm["percussive_energy_ratio"],
        "pulse_clarity": rhythm["pulse_clarity"],
        "candidate_bpm": round(cand_bpm, 2),
        "dist_subbass_bpm": round(abs(cand_bpm - rhythm["bpm_sub"]), 2),
        "dist_midhigh_bpm": round(abs(cand_bpm - rhythm["bpm_mid"]), 2),
        "dist_fullband_bpm": round(abs(cand_bpm - rhythm["bpm_full"]), 2),
        "octave_multiplier": mult,
    }


def _acoustic_prior_logit(feat: dict[str, float]) -> float:
    bpm = feat["candidate_bpm"]
    elec = feat["ast_electronic_kick"]
    clap = feat["ast_clapping_perc"]
    acous = feat["ast_acoustic_vocal"]
    sub_ratio = feat["sub_clap_energy_ratio"]

    sub_align = math.exp(-0.5 * (feat["dist_subbass_bpm"] / 6.0) ** 2)
    full_align = math.exp(-0.5 * (feat["dist_fullband_bpm"] / 6.0) ** 2)
    mid_align = math.exp(-0.5 * (feat["dist_midhigh_bpm"] / 7.0) ** 2)

    is_electronic_dominant = (elec > 0.35 or sub_ratio > 1.8) and (elec >= clap * 0.85)
    if is_electronic_dominant:
        logit = 2.2 * sub_align + 1.4 * full_align + 0.5 * mid_align
        if 150.0 <= bpm <= 220.0:
            logit += 1.45 * max(elec, min(1.0, sub_ratio / 3.0))
        elif bpm < 105.0:
            logit -= 1.25 * max(elec, min(1.0, sub_ratio / 3.0))
    else:
        logit = 1.9 * full_align + 1.3 * mid_align + 0.9 * sub_align
        if 75.0 <= bpm <= 136.0:
            logit += 1.35 * max(clap, acous, 0.45)
        elif bpm > 142.0:
            logit -= 1.85 * max(clap, acous, 0.50)

    if feat["octave_multiplier"] == 1.0:
        logit += 0.35

    return float(logit)


def load_bpm_meta_model(model_path: Path | None = None) -> dict[str, Any] | None:
    target = model_path if model_path is not None else MODEL_PATH
    if target.exists():
        try:
            return joblib.load(target)
        except Exception:
            return None
    return None


def rank_bpm_hypotheses(
    scene: dict[str, float],
    rhythm: dict[str, Any],
    model_path: Path | None = None,
) -> list[tuple[int, dict[str, float], float, str]]:
    base_estimates = [rhythm["bpm_sub"], rhythm["bpm_full"], rhythm["bpm_mid"]]
    if rhythm.get("bpm_madmom"):
        base_estimates.append(float(rhythm["bpm_madmom"]))

    raw_candidates: list[tuple[int, float]] = []
    for base in base_estimates:
        for mult in (0.5, 1.0, 2.0):
            cand = round(base * mult)
            if 60 <= cand <= 215:
                raw_candidates.append((cand, mult))

    clustered: dict[int, float] = {}
    for cand, mult in sorted(raw_candidates, key=lambda x: abs(x[1] - 1.0)):
        existing = next((k for k in clustered if abs(k - cand) <= 2), None)
        if existing is None:
            clustered[cand] = mult

    bundle = load_bpm_meta_model(model_path)
    clf = bundle["model"] if bundle else None
    sample_count = int(bundle.get("sample_count", 0)) if bundle else 0
    mode = "AST+ML-BPM" if clf is not None else "AST+HPSS"
    rf_weight = min(0.85, max(0.25, sample_count / 60.0)) if clf is not None else 0.0

    scored_logits: list[tuple[int, dict[str, float], float]] = []
    for cand_bpm, mult in clustered.items():
        feat = _build_hypothesis_features(float(cand_bpm), mult, scene, rhythm)
        prior_logit = _acoustic_prior_logit(feat)
        if clf is not None:
            vec = np.array([[feat[name] for name in FEATURE_NAMES]], dtype=float)
            rf_prob = float(np.clip(clf.predict_proba(vec)[0][1], 0.02, 0.98))
            rf_logit = math.log(rf_prob / (1.0 - rf_prob))
            combined_logit = rf_weight * rf_logit + (1.0 - rf_weight) * prior_logit
        else:
            combined_logit = prior_logit
        scored_logits.append((cand_bpm, feat, combined_logit))

    max_l = max(item[2] for item in scored_logits)
    exps = [math.exp(item[2] - max_l) for item in scored_logits]
    sum_exp = sum(exps) or 1.0

    ranked = [
        (bpm, feat, float(exp_val / sum_exp), mode)
        for (bpm, feat, _), exp_val in zip(scored_logits, exps)
    ]
    ranked.sort(key=lambda item: item[2], reverse=True)
    return ranked


def save_bpm_feedback(
    file_name: str,
    hypotheses: list[tuple[int, dict[str, float], float, str]],
    chosen_bpm: int,
    db_path: Path = DB_PATH,
) -> None:
    init_bpm_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        for bpm, feat, _conf, _mode in hypotheses:
            label = 1 if abs(bpm - chosen_bpm) <= 3 else 0
            conn.execute(
                """
                INSERT INTO bpm_training_data (file_name, candidate_bpm, features_json, label)
                VALUES (?, ?, ?, ?)
                """,
                (file_name, float(bpm), json.dumps(feat), label),
            )
        conn.commit()


def train_bpm_meta_model(db_path: Path = DB_PATH, model_path: Path | None = None) -> bool:
    target = model_path if model_path is not None else MODEL_PATH
    init_bpm_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT features_json, label FROM bpm_training_data").fetchall()

    if len(rows) < 6:
        return False

    X = np.array(
        [[json.loads(f_json).get(name, 0.0) for name in FEATURE_NAMES] for f_json, _ in rows],
        dtype=float,
    )
    y = np.array([int(lbl) for _, lbl in rows], dtype=int)
    unique, counts = np.unique(y, return_counts=True)
    if len(unique) < 2 or min(counts) < 3:
        return False

    clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=4,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced",
    )
    n_splits = min(5, int(min(counts)))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    f1 = float(np.mean(cross_val_score(clf, X, y, cv=cv, scoring="f1")))

    clf.fit(X, y)
    joblib.dump(
        {"model": clf, "feature_names": FEATURE_NAMES, "sample_count": len(rows), "cv_f1": f1},
        target,
    )
    print(f"    [ML-BPM] Meta-clasificador actualizado ({len(rows)} muestras | F1 CV: {f1:.1%})")
    return True




class _AudioPreviewPlayer:
    """Reproduce en segundo plano el fragmento PCM ya decodificado mediante winsound."""

    def __init__(self, y: np.ndarray, sr: int = 22050) -> None:
        self.y = y
        self.sr = sr
        self.wav_path: str | None = None
        self.active = False
        self.paused = False

    def start(self) -> bool:
        self.stop()
        if sys.platform != "win32" or self.y.size == 0:
            return False
        try:
            import winsound

            from scipy.io import wavfile

            pcm16 = np.int16(np.clip(self.y, -1.0, 1.0) * 32767)
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            self.wav_path = tmp.name
            tmp.close()
            wavfile.write(self.wav_path, self.sr, pcm16)
            flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP
            winsound.PlaySound(self.wav_path, flags)
            self.active = True
            self.paused = False
            return True
        except Exception:
            self.stop()
            return False

    def toggle(self) -> None:
        if sys.platform != "win32" or not self.wav_path:
            return
        import winsound

        if not self.paused:
            winsound.PlaySound(None, winsound.SND_PURGE)
            self.paused = True
        else:
            flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP
            winsound.PlaySound(self.wav_path, flags)
            self.paused = False

    def stop(self) -> None:
        if sys.platform == "win32":
            try:
                import winsound

                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        if self.wav_path and os.path.exists(self.wav_path):
            try:
                os.unlink(self.wav_path)
            except OSError:
                pass
        self.wav_path = None
        self.active = False
        self.paused = False


def compute_bpm_from_taps(timestamps: list[float]) -> int | None:
    if len(timestamps) < 2:
        return None
    intervals = np.diff(np.array(timestamps, dtype=float))
    valid = intervals[intervals > 0.15]
    if valid.size == 0:
        return None
    return int(round(60.0 / float(np.median(valid))))


def snap_bpm_to_candidates(
    raw_bpm: int,
    ranked: list[tuple[int, dict[str, float], float, str]],
) -> int:
    """Ajusta el pulso humano (Tap Tempo) al candidato DSP/ML más cercano dentro de +-3.5%."""
    if not ranked:
        return raw_bpm
    tolerance = max(4, round(raw_bpm * 0.035))
    closest_bpm = min((item[0] for item in ranked), key=lambda c: abs(c - raw_bpm))
    if abs(closest_bpm - raw_bpm) <= tolerance:
        return closest_bpm
    return raw_bpm


def parse_manual_bpm(raw_value: str, min_bpm: int = 40, max_bpm: int = 300) -> int:
    """Valida una entrada manual de BPM dentro de [40, 300] y evita tecleos erróneos."""
    cleaned = raw_value.strip().replace(",", ".")
    if not cleaned:
        raise ValueError("Entrada vacía")
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"'{raw_value}' no es un número válido") from exc
    if not math.isfinite(val) or val < min_bpm or val > max_bpm:
        raise ValueError(f"El BPM debe estar entre {min_bpm} y {max_bpm}")
    return int(round(val))


def delete_bpm_feedback(file_name: str, db_path: Path = DB_PATH) -> int:
    """Elimina las muestras previas de una canción en SQLite antes de re-etiquetarla."""
    init_bpm_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM bpm_training_data WHERE file_name = ?", (file_name,))
        conn.commit()
        return int(cur.rowcount)


def get_last_feedback_filename(db_path: Path = DB_PATH) -> str | None:
    """Devuelve el nombre del último archivo etiquetado en bpm_training_data."""
    init_bpm_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT file_name FROM bpm_training_data ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return str(row[0]) if row and row[0] else None


def _interactive_tap_tempo() -> int | None:
    print("  [Tap Tempo] Pulsa ENTER al ritmo del beat (4-8 golpes, 'q' fijar, 'c' cancelar):")
    taps: list[float] = []
    while True:
        raw = input(f"    Golpe {len(taps) + 1}: ").strip().lower()
        if raw == "c":
            return None
        if raw == "q":
            break
        taps.append(time.perf_counter())
        est = compute_bpm_from_taps(taps)
        if est is not None:
            print(f"      -> Estimación actual: {est} BPM")
        if len(taps) >= 8:
            break
    if len(taps) < 4:
        print("  [Error] Se necesitan al menos 4 golpes para calcular un tempo fiable.")
        return None
    final_est = compute_bpm_from_taps(taps)
    if final_est is None or final_est < 40 or final_est > 300:
        print("  [Error] Tempo fuera de rango válido (40-300 BPM). No se ha guardado nada.")
        return None
    return final_est


def classify_track_bpm(
    ruta_audio: str,
    interactive: bool = False,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    db_path: Path = DB_PATH,
    model_path: Path | None = None,
    can_go_back: bool = False,
    force_review: bool = False,
) -> tuple[int, str]:
    y, sr = librosa.load(ruta_audio, sr=22050, offset=25.0, duration=40.0)
    if y.size == 0:
        y, sr = librosa.load(ruta_audio, sr=22050, duration=40.0)

    scene = extract_deep_acoustic_scene(y, sr=sr)
    rhythm = extract_multiband_rhythm(y, sr=sr, ruta_audio=ruta_audio)
    ranked = rank_bpm_hypotheses(scene, rhythm, model_path=model_path)

    best_bpm, _feat, conf, mode = ranked[0]
    if not force_review and (conf >= confidence_threshold or not interactive):
        return best_bpm, f"{mode} {conf:.0%}"

    file_name = Path(ruta_audio).name
    player = _AudioPreviewPlayer(y, sr=sr)
    playing = player.start()
    try:
        print(f"\n[Revisión BPM - Confianza {conf:.0%}] {file_name}")
        if playing:
            print("  [Audio] Reproduciendo fragmento 0:25 en bucle...")
        print(
            f"  Escena AST -> Elec/Kick: {scene['ast_electronic_kick']:.0%} | "
            f"Palmas/Perc: {scene['ast_clapping_perc']:.0%} | "
            f"Acústico/Vocal: {scene['ast_acoustic_vocal']:.0%} | "
            f"Ratio Sub/Clap: {rhythm['sub_clap_energy_ratio']:.2f}"
        )
        top_options = ranked[:3]
        for idx, (cand_bpm, _f, cand_conf, _m) in enumerate(top_options, start=1):
            print(f"  [{idx}] {cand_bpm} BPM (confianza {cand_conf:.0%})")

        menu = "  [P] Pausar / Reanudar audio | [T] Tap Tempo | [M] Introducir BPM manual"
        if can_go_back:
            menu += " | [A] Corregir anterior"
        print(menu)

        while True:
            choice = input("  Selecciona opción [1]: ").strip().lower()
            if choice == "":
                chosen_bpm = best_bpm
                break
            if choice == "a" and can_go_back:
                return -1, "BACK"
            if choice == "p":
                player.toggle()
                estado = "Pausado" if player.paused else "Reproduciendo"
                print(f"  [Audio] {estado}")
                continue
            if choice == "t":
                tapped = _interactive_tap_tempo()
                if tapped is None:
                    continue
                snapped = snap_bpm_to_candidates(tapped, ranked)
                if snapped != tapped:
                    print(f"  [Snap] Pulso ({tapped} BPM) ajustado al candidato exacto: {snapped} BPM")
                chosen_bpm = snapped
                break
            if choice == "m":
                raw_manual = input("  Escribe el BPM exacto (40-300) o 'c' para volver: ").strip()
                if raw_manual.lower() in ("c", "q"):
                    continue
                try:
                    chosen_bpm = parse_manual_bpm(raw_manual)
                    break
                except ValueError as exc:
                    print(f"  [Error] {exc}. No se ha guardado nada.")
                    continue
            if choice.isdigit() and 1 <= int(choice) <= len(top_options):
                chosen_bpm = top_options[int(choice) - 1][0]
                break
            valid_keys = "Enter, 1-3, P, T, M" + (" o A" if can_go_back else "")
            print(f"  [Error] Opción no válida. Usa {valid_keys}.")
    finally:
        player.stop()

    delete_bpm_feedback(file_name, db_path=db_path)
    save_bpm_feedback(file_name, ranked, chosen_bpm, db_path=db_path)
    train_bpm_meta_model(db_path=db_path, model_path=model_path)
    return chosen_bpm, "Manual-Supervisado"
