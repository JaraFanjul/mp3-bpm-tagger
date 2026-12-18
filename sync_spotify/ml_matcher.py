"""
Motor de Machine Learning supervisado para emparejamiento Spotify - YouTube.
"""

import json
import math
import re
import sqlite3
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

DB_PATH = Path("sync_spotify/sync_history.db")
MODEL_PATH = Path("sync_spotify/track_matcher_model.joblib")

FEATURE_NAMES = [
    "title_similarity",
    "track_in_title",
    "artist_in_title",
    "duration_diff_sec",
    "duration_ratio",
    "is_extended_mix",
    "is_topic_channel",
    "has_official_kw",
    "has_penalty_kw",
    "log_views",
]

PENALTY_TERMS = (
    "live", "cover", "sped up", "slowed", "nightcore", "karaoke",
    "mashup", "megamix", "session", "sesion", "1 hour", "tutorial",
)


def init_ml_tables(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS match_training_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                spotify_track_id TEXT,
                spotify_query TEXT,
                yt_url TEXT,
                yt_title TEXT,
                yt_channel TEXT,
                features_json TEXT NOT NULL,
                label INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def _clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[\(\[\{].*?[\)\]\}]", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_candidate_features(
    candidate: dict[str, Any],
    sp_artist: str,
    sp_title: str,
    sp_duration_sec: float,
) -> dict[str, float]:
    raw_yt_title = (candidate.get("title") or "").lower()
    raw_channel = (candidate.get("channel") or candidate.get("uploader") or "").lower()

    clean_sp_full = _clean_text(f"{sp_artist} {sp_title}")
    clean_yt_title = _clean_text(raw_yt_title)
    clean_yt_channel = _clean_text(re.sub(r"\s*-\s*topic$", "", raw_channel))
    clean_yt_combined = f"{clean_yt_channel} {clean_yt_title}".strip()
    clean_sp_title = _clean_text(sp_title)
    primary_artist = _clean_text(sp_artist.split(",")[0])

    sim_title_only = SequenceMatcher(None, clean_sp_full, clean_yt_title).ratio()
    sim_channel_title = SequenceMatcher(None, clean_sp_full, clean_yt_combined).ratio()
    title_similarity = max(sim_title_only, sim_channel_title)

    if clean_sp_title and clean_sp_title in clean_yt_title:
        track_in_title = 1.0
    else:
        track_in_title = SequenceMatcher(None, clean_sp_title, clean_yt_title).ratio()

    artist_in_title = 1.0 if (
        primary_artist
        and (primary_artist in clean_yt_title or primary_artist in clean_yt_channel)
    ) else 0.0

    yt_dur = float(candidate.get("duration") or 0.0)
    sp_dur = max(float(sp_duration_sec or 0.0), 1.0)
    if sp_duration_sec and sp_duration_sec > 0 and yt_dur > 0:
        duration_diff_sec = abs(yt_dur - sp_dur)
        duration_ratio = yt_dur / sp_dur
    else:
        duration_diff_sec = 0.0
        duration_ratio = 1.0

    has_ext_kw = ("extended" in raw_yt_title) or ("original mix" in raw_yt_title)
    is_extended_mix = 1.0 if (has_ext_kw and 1.15 <= duration_ratio <= 2.25) else 0.0
    is_topic_channel = 1.0 if raw_channel.endswith("- topic") else 0.0
    has_official_kw = 1.0 if any(k in raw_yt_title for k in ("official", "audio", "release", "hq")) else 0.0
    has_penalty_kw = 1.0 if any(k in raw_yt_title for k in PENALTY_TERMS) else 0.0

    views = float(candidate.get("view_count") or 0.0)
    log_views = math.log10(views + 1.0) if views > 0 else 0.0

    return {
        "title_similarity": round(title_similarity, 4),
        "track_in_title": round(track_in_title, 4),
        "artist_in_title": artist_in_title,
        "duration_diff_sec": round(duration_diff_sec, 2),
        "duration_ratio": round(duration_ratio, 4),
        "is_extended_mix": is_extended_mix,
        "is_topic_channel": is_topic_channel,
        "has_official_kw": has_official_kw,
        "has_penalty_kw": has_penalty_kw,
        "log_views": round(log_views, 4),
    }


def _heuristic_score(feat: dict[str, float]) -> float:
    score = (
        0.42 * feat["title_similarity"]
        + 0.24 * feat["track_in_title"]
        + 0.14 * feat["artist_in_title"]
    )
    if feat["is_topic_channel"] == 1.0:
        score += 0.15
    if feat["is_extended_mix"] == 1.0:
        score += 0.14
    if feat["has_official_kw"] == 1.0:
        score += 0.05

    ratio = feat["duration_ratio"]
    if 0.90 <= ratio <= 1.15:
        score += 0.14
    elif feat["is_extended_mix"] == 1.0:
        score += 0.08
    elif ratio < 0.65 or ratio > 2.30:
        score -= 0.35
    else:
        score -= 0.08

    if feat["has_penalty_kw"] == 1.0:
        score -= 0.35

    return float(min(max(score, 0.01), 0.99))


def load_trained_model(model_path: Path | None = None) -> dict[str, Any] | None:
    target_path = model_path if model_path is not None else MODEL_PATH
    if target_path.exists():
        try:
            return joblib.load(target_path)
        except Exception:
            return None
    return None


def score_candidates(
    candidates: list[dict[str, Any]],
    sp_artist: str,
    sp_title: str,
    sp_duration_sec: float,
) -> list[tuple[dict[str, Any], dict[str, float], float, str]]:
    bundle = load_trained_model()
    clf = bundle["model"] if bundle else None
    sample_count = int(bundle.get("sample_count", 0)) if bundle else 0
    mode = "ML-RF" if clf is not None else "Heuristica"
    rf_weight = min(1.0, max(0.25, sample_count / 90.0)) if clf is not None else 0.0

    scored = []
    for cand in candidates:
        if not cand:
            continue
        feat = extract_candidate_features(cand, sp_artist, sp_title, sp_duration_sec)
        heur_prob = _heuristic_score(feat)
        if clf is not None:
            vec = np.array([[feat[name] for name in FEATURE_NAMES]], dtype=float)
            rf_prob = float(clf.predict_proba(vec)[0][1])
            prob = rf_weight * rf_prob + (1.0 - rf_weight) * heur_prob
        else:
            prob = heur_prob
        scored.append((cand, feat, prob, mode))

    scored.sort(key=lambda item: item[2], reverse=True)
    return scored


def save_feedback(
    spotify_track_id: str,
    spotify_query: str,
    shown_candidates: list[tuple[dict[str, Any], dict[str, float], float, str]],
    chosen_index: int | None,
    db_path: Path = DB_PATH,
) -> None:
    init_ml_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        for idx, (cand, feat, _prob, _mode) in enumerate(shown_candidates):
            label = 1 if (chosen_index is not None and idx == chosen_index) else 0
            yt_url = cand.get("webpage_url") or cand.get("url") or ""
            yt_title = cand.get("title") or ""
            yt_channel = cand.get("channel") or cand.get("uploader") or ""
            conn.execute(
                """
                INSERT INTO match_training_data
                (spotify_track_id, spotify_query, yt_url, yt_title, yt_channel, features_json, label)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (spotify_track_id, spotify_query, yt_url, yt_title, yt_channel, json.dumps(feat), label),
            )
        conn.commit()


def train_and_evaluate_model(db_path: Path = DB_PATH, model_path: Path | None = None) -> bool:
    target_model = model_path if model_path is not None else MODEL_PATH
    init_ml_tables(db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT features_json, label FROM match_training_data").fetchall()

    if len(rows) < 12:
        print(f"\n[ML] Muestras acumuladas: {len(rows)}/12 minimas para entrenar el modelo.")
        return False

    X_list = []
    y_list = []
    for f_json, label in rows:
        feat = json.loads(f_json)
        X_list.append([feat.get(name, 0.0) for name in FEATURE_NAMES])
        y_list.append(int(label))

    X = np.array(X_list, dtype=float)
    y = np.array(y_list, dtype=int)
    unique, counts = np.unique(y, return_counts=True)
    if len(unique) < 2 or min(counts) < 3:
        print("\n[ML] Se necesitan al menos 3 ejemplos positivos y 3 negativos para entrenar.")
        return False

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=4,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced",
    )

    n_splits = min(5, int(min(counts)))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    f1_scores = cross_val_score(clf, X, y, cv=cv, scoring="f1")
    acc_scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")

    clf.fit(X, y)
    joblib.dump(
        {
            "model": clf,
            "feature_names": FEATURE_NAMES,
            "sample_count": len(rows),
            "cv_f1": float(np.mean(f1_scores)),
            "cv_accuracy": float(np.mean(acc_scores)),
        },
        target_model,
    )

    print("\n============================================================")
    print(f"[ML] Modelo Random Forest actualizado ({len(rows)} muestras)")
    print(f"[ML] Validacion Cruzada ({n_splits}-Fold) -> Accuracy: {np.mean(acc_scores):.1%} | F1: {np.mean(f1_scores):.1%}")
    importances = sorted(zip(FEATURE_NAMES, clf.feature_importances_), key=lambda x: x[1], reverse=True)
    top_str = ", ".join(f"{name}={imp:.2f}" for name, imp in importances[:4])
    print(f"[ML] Variables mas influyentes: {top_str}")
    print("============================================================\n")
    return True
