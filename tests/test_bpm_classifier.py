import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import bpm_classifier  # noqa: E402


def _make_pulse_train(bpm: float, freq_hz: float, duration_sec: float = 12.0, sr: int = 22050) -> np.ndarray:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    y = np.zeros_like(t)
    beat_interval = 60.0 / bpm
    for beat_t in np.arange(0.0, duration_sec, beat_interval):
        idx = int(beat_t * sr)
        burst_len = min(int(0.08 * sr), len(y) - idx)
        tau = np.arange(burst_len) / sr
        env = np.exp(-tau * 45.0)
        y[idx : idx + burst_len] += env * np.sin(2.0 * np.pi * freq_hz * tau)
    return y.astype(np.float32)


def test_electronic_kick_174_bpm_avoids_half_tempo(tmp_path):
    y_kick = _make_pulse_train(bpm=174.0, freq_hz=65.0)
    rhythm = bpm_classifier.extract_multiband_rhythm(y_kick, sr=22050)
    scene = {
        "ast_electronic_kick": 0.88,
        "ast_clapping_perc": 0.05,
        "ast_acoustic_vocal": 0.04,
        "ast_hiphop_rock": 0.10,
    }
    ranked = bpm_classifier.rank_bpm_hypotheses(
        scene, rhythm, model_path=tmp_path / "missing_bpm_model.joblib"
    )
    best_bpm, _feat, conf, _mode = ranked[0]
    assert 170 <= best_bpm <= 178
    assert conf >= 0.65


def test_clapping_rhythm_92_bpm_avoids_double_tempo(tmp_path):
    y_clap = _make_pulse_train(bpm=92.0, freq_hz=2400.0)
    rhythm = bpm_classifier.extract_multiband_rhythm(y_clap, sr=22050)
    scene = {
        "ast_electronic_kick": 0.04,
        "ast_clapping_perc": 0.85,
        "ast_acoustic_vocal": 0.72,
        "ast_hiphop_rock": 0.15,
    }
    ranked = bpm_classifier.rank_bpm_hypotheses(
        scene, rhythm, model_path=tmp_path / "missing_bpm_model.joblib"
    )
    best_bpm, _feat, conf, _mode = ranked[0]
    assert 88 <= best_bpm <= 96


def test_bpm_active_learning_and_model_training(tmp_path):
    db_file = tmp_path / "test_bpm.db"
    model_file = tmp_path / "bpm_meta.joblib"
    scene = {
        "ast_electronic_kick": 0.10,
        "ast_clapping_perc": 0.80,
        "ast_acoustic_vocal": 0.75,
        "ast_hiphop_rock": 0.10,
    }
    rhythm = {
        "bpm_sub": 90.0,
        "bpm_mid": 180.0,
        "bpm_full": 90.0,
        "bpm_madmom": None,
        "sub_clap_energy_ratio": 0.35,
        "percussive_energy_ratio": 0.45,
        "pulse_clarity": 0.78,
    }

    for i in range(5):
        ranked = bpm_classifier.rank_bpm_hypotheses(scene, rhythm, model_path=model_file)
        bpm_classifier.save_bpm_feedback(f"track_{i}.mp3", ranked, chosen_bpm=90, db_path=db_file)

    trained = bpm_classifier.train_bpm_meta_model(db_path=db_file, model_path=model_file)
    assert trained is True
    assert model_file.exists()

def test_compute_bpm_from_taps():
    taps = [10.0, 10.625, 11.25, 11.875, 12.5]
    assert bpm_classifier.compute_bpm_from_taps(taps) == 96

def test_snap_tap_to_closest_candidate():
    from src.bpm_sorter import carpeta_por_bpm

    ranked = [
        (94, {}, 0.68, "AST+HPSS"),
        (188, {}, 0.25, "AST+HPSS"),
    ]
    assert bpm_classifier.snap_bpm_to_candidates(191, ranked) == 188
    assert bpm_classifier.snap_bpm_to_candidates(130, ranked) == 130
    assert carpeta_por_bpm(157) == "140-159_BPM"

def test_parse_manual_bpm_validation():
    import pytest

    assert bpm_classifier.parse_manual_bpm("128") == 128
    assert bpm_classifier.parse_manual_bpm("128,6") == 129
    for bad in ("", "abc", "-90", "15", "450", "nan"):
        with pytest.raises(ValueError):
            bpm_classifier.parse_manual_bpm(bad)

def test_parse_manual_bpm_and_feedback_cleanup(tmp_path):
    import pytest

    assert bpm_classifier.parse_manual_bpm("128") == 128
    assert bpm_classifier.parse_manual_bpm("128,6") == 129
    for bad in ("", "abc", "-90", "15", "450", "nan"):
        with pytest.raises(ValueError):
            bpm_classifier.parse_manual_bpm(bad)

    db_file = tmp_path / "cleanup.db"
    ranked = [(120, {"candidate_bpm": 120.0}, 0.9, "AST+HPSS")]
    bpm_classifier.save_bpm_feedback("wrong_song.mp3", ranked, chosen_bpm=120, db_path=db_file)
    assert bpm_classifier.get_last_feedback_filename(db_path=db_file) == "wrong_song.mp3"
    deleted = bpm_classifier.delete_bpm_feedback("wrong_song.mp3", db_path=db_file)
    assert deleted == 1
    assert bpm_classifier.get_last_feedback_filename(db_path=db_file) is None
