import ml_matcher
import spotify_sync


class _DummyYDL:
    def __init__(self, entries):
        self._entries = entries

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def extract_info(self, query, download=False):
        return {"entries": self._entries}


def test_get_cookie_opts_file_and_browser(tmp_path, monkeypatch):
    missing = tmp_path / "missing_cookies.txt"
    monkeypatch.setattr(spotify_sync, "COOKIES_FILE", missing)
    monkeypatch.delenv("YT_COOKIES_BROWSER", raising=False)
    assert spotify_sync.get_cookie_opts() == {}

    monkeypatch.setenv("YT_COOKIES_BROWSER", "firefox")
    assert spotify_sync.get_cookie_opts() == {"cookiesfrombrowser": ("firefox",)}

    cookie_file = tmp_path / "cookies.txt"
    cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    monkeypatch.setattr(spotify_sync, "COOKIES_FILE", cookie_file)
    assert spotify_sync.get_cookie_opts() == {"cookiefile": str(cookie_file)}


def test_find_best_youtube_url_accepts_extended_mix(tmp_path, monkeypatch):
    monkeypatch.setattr(ml_matcher, "MODEL_PATH", tmp_path / "missing_model.joblib")
    entries = [
        {
            "title": "Angerfist - Knock Knock (Sped Up)",
            "channel": "RandomUser",
            "duration": 145,
            "webpage_url": "https://youtube.com/watch?v=bad1",
        },
        {
            "title": "Angerfist - Knock Knock (Extended Mix)",
            "channel": "Angerfist - Topic",
            "duration": 255,
            "webpage_url": "https://youtube.com/watch?v=good1",
        },
    ]
    monkeypatch.setattr(spotify_sync.yt_dlp, "YoutubeDL", lambda opts: _DummyYDL(entries))
    url = spotify_sync.find_best_youtube_url("Knock Knock", "Angerfist", 180.0)
    assert url == "https://youtube.com/watch?v=good1"


def test_find_best_youtube_url_rejects_unrelated_track(tmp_path, monkeypatch):
    monkeypatch.setattr(ml_matcher, "MODEL_PATH", tmp_path / "missing_model.joblib")
    entries = [
        {
            "title": "Podcast Episodio 42 Entrevista Completa",
            "channel": "Canal Variado",
            "duration": 3400,
            "webpage_url": "https://youtube.com/watch?v=unrelated",
        }
    ]
    monkeypatch.setattr(spotify_sync.yt_dlp, "YoutubeDL", lambda opts: _DummyYDL(entries))
    url = spotify_sync.find_best_youtube_url("Knock Knock", "Angerfist", 180.0)
    assert url is None


def test_failed_log_lifecycle(tmp_path, monkeypatch):
    log_file = tmp_path / "canciones_no_descargadas.txt"
    monkeypatch.setattr(spotify_sync, "FAILED_LOG_PATH", log_file)

    spotify_sync.log_failed_track("Hardcore", "Sefa", "Calling", "Motivo 1")
    spotify_sync.log_failed_track("Hardcore", "Sefa", "Calling", "Motivo 2")
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "Motivo 2" in lines[0]

    spotify_sync.remove_from_failed_log("Hardcore", "Sefa", "Calling")
    assert not log_file.exists()
