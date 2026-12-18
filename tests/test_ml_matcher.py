import ml_matcher


def test_extract_features_extended_mix():
    candidate = {
        "title": "Sefa - Calling (Extended Mix)",
        "channel": "Sefa - Topic",
        "duration": 270,
        "view_count": 150000,
    }
    feat = ml_matcher.extract_candidate_features(candidate, "Sefa", "Calling", 180.0)
    assert feat["is_extended_mix"] == 1.0
    assert feat["is_topic_channel"] == 1.0
    assert feat["has_penalty_kw"] == 0.0
    assert 1.45 <= feat["duration_ratio"] <= 1.55


def test_extract_features_penalty_keywords():
    candidate = {
        "title": "Sefa - Calling (Sped Up 1 Hour Version)",
        "channel": "Nightcore Channel",
        "duration": 3600,
        "view_count": 5000,
    }
    feat = ml_matcher.extract_candidate_features(candidate, "Sefa", "Calling", 180.0)
    assert feat["has_penalty_kw"] == 1.0
    assert feat["is_extended_mix"] == 0.0


def test_score_candidates_ranks_valid_track_first(tmp_path, monkeypatch):
    monkeypatch.setattr(ml_matcher, "MODEL_PATH", tmp_path / "missing_model.joblib")
    candidates = [
        {"title": "Dr. Peacock - Trip to Valhalla (Live Set)", "channel": "Random", "duration": 2400},
        {"title": "Dr. Peacock - Trip to Valhalla (Extended Mix)", "channel": "Dr. Peacock - Topic", "duration": 265},
    ]
    ranked = ml_matcher.score_candidates(candidates, "Dr. Peacock", "Trip to Valhalla", 185.0)
    assert len(ranked) == 2
    assert "Extended Mix" in ranked[0][0]["title"]
    assert ranked[0][2] > ranked[1][2]
    assert ranked[0][3] == "Heuristica"


def test_feedback_and_random_forest_training(tmp_path, monkeypatch):
    db_file = tmp_path / "test_sync.db"
    model_file = tmp_path / "test_model.joblib"
    monkeypatch.setattr(ml_matcher, "MODEL_PATH", model_file)

    sample_candidates = [
        {"title": "Artista - Tema (Original Mix)", "channel": "Artista - Topic", "duration": 240, "view_count": 10000},
        {"title": "Artista - Tema (Sped Up)", "channel": "User123", "duration": 140, "view_count": 500},
        {"title": "Artista - Tema (1 Hour Loop)", "channel": "Loops", "duration": 3600, "view_count": 200},
    ]
    scored = ml_matcher.score_candidates(sample_candidates, "Artista", "Tema", 180.0)

    for i in range(4):
        ml_matcher.save_feedback(f"track_{i}", "Artista - Tema", scored, chosen_index=0, db_path=db_file)

    trained = ml_matcher.train_and_evaluate_model(db_path=db_file, model_path=model_file)
    assert trained is True
    assert model_file.exists()

    rescored = ml_matcher.score_candidates(sample_candidates, "Artista", "Tema", 180.0)
    assert rescored[0][3] == "ML-RF"
    assert "Original Mix" in rescored[0][0]["title"]

def test_topic_channel_combines_artist_and_title():
    candidate = {
        "title": "Stan (feat. Dido)",
        "channel": "The New Experience Vol.2 - Topic",
        "duration": 210,
        "view_count": 25000,
    }
    feat = ml_matcher.extract_candidate_features(candidate, "The New Experience Vol.2", "Stan", 210.0)
    assert feat["title_similarity"] >= 0.70
    assert feat["is_topic_channel"] == 1.0
