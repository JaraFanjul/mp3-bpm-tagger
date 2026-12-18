import os
import random
import re
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import spotipy
import yt_dlp
from dotenv import load_dotenv
from mutagen.easyid3 import EasyID3
from mutagen.id3 import ID3NoHeaderError
from spotipy.oauth2 import SpotifyOAuth
from yt_dlp.utils import DownloadError

try:
    from ml_matcher import score_candidates
except ImportError:
    from sync_spotify.ml_matcher import score_candidates

load_dotenv()

OUTPUT_DIR = Path("musica_desordenada")
DB_PATH = Path("sync_spotify/sync_history.db")
FAILED_LOG_PATH = Path("sync_spotify/canciones_no_descargadas.txt")
COOKIES_FILE = Path("sync_spotify/cookies.txt")
MATCH_CONFIDENCE_THRESHOLD = 0.55
DOWNLOAD_DELAY_RANGE_SEC = (1.5, 3.5)
BANNED_KEYWORDS = ("live", "cover", "sped up", "slowed", "nightcore", "karaoke")


def get_ffmpeg_path() -> str:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    winget_link = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
    if winget_link.exists():
        return str(winget_link)
    return imageio_ffmpeg.get_ffmpeg_exe()


def get_cookie_opts() -> dict[str, Any]:
    if COOKIES_FILE.exists():
        return {"cookiefile": str(COOKIES_FILE)}
    browser = os.getenv("YT_COOKIES_BROWSER", "").strip()
    if browser:
        return {"cookiesfrombrowser": (browser,)}
    return {}


FFMPEG_PATH = get_ffmpeg_path()


def init_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS downloaded_tracks (
            track_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            artist TEXT NOT NULL,
            playlist_name TEXT,
            file_path TEXT,
            downloaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    return conn


def is_already_downloaded(conn: sqlite3.Connection, track_id: str) -> bool:
    cur = conn.execute("SELECT 1 FROM downloaded_tracks WHERE track_id = ?", (track_id,))
    return cur.fetchone() is not None


def log_failed_track(playlist_name: str, artist: str, title: str, reason: str) -> None:
    FAILED_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"[{playlist_name}] {artist} - {title} | Motivo:"
    entry_line = f"{prefix} {reason}"
    lines = FAILED_LOG_PATH.read_text(encoding="utf-8").splitlines() if FAILED_LOG_PATH.exists() else []
    lines = [line for line in lines if not line.startswith(prefix)]
    lines.append(entry_line)
    FAILED_LOG_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def remove_from_failed_log(playlist_name: str, artist: str, title: str) -> None:
    if not FAILED_LOG_PATH.exists():
        return
    prefix = f"[{playlist_name}] {artist} - {title} | Motivo:"
    lines = FAILED_LOG_PATH.read_text(encoding="utf-8").splitlines()
    updated = [line for line in lines if not line.startswith(prefix)]
    if updated:
        FAILED_LOG_PATH.write_text("\n".join(updated) + "\n", encoding="utf-8")
    else:
        FAILED_LOG_PATH.unlink(missing_ok=True)


def sanitize_filename(name: str) -> str:
    return re.sub(r"[\\/*?:<>|]", "", name).replace(chr(34), "").strip()


def find_best_youtube_url(title: str, artist: str, target_duration_sec: float) -> str | None:
    query = f"ytsearch6:{artist} - {title}"
    search_opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "socket_timeout": 30,
        "retries": 3,
        **get_cookie_opts(),
    }
    title_lower = title.lower()

    with yt_dlp.YoutubeDL(search_opts) as ydl:
        info = ydl.extract_info(query, download=False)
        entries = info.get("entries", []) if info else []

    valid_entries = []
    for entry in entries:
        if not entry:
            continue
        yt_title = (entry.get("title") or "").lower()
        if any(bad in yt_title and bad not in title_lower for bad in BANNED_KEYWORDS):
            continue
        valid_entries.append(entry)

    if not valid_entries:
        return None

    ranked = score_candidates(valid_entries, artist, title, target_duration_sec)
    best_cand, feat, prob, mode = ranked[0]
    best_title = best_cand.get("title") or ""

    if prob >= MATCH_CONFIDENCE_THRESHOLD:
        ext_tag = " [Extended]" if feat.get("is_extended_mix") == 1.0 else ""
        print(f"    [Match {prob:.0%} {mode}]{ext_tag} {best_title}")
        vid_id = best_cand.get("id")
        fallback_url = f"https://www.youtube.com/watch?v={vid_id}" if vid_id else None
        return best_cand.get("webpage_url") or best_cand.get("url") or fallback_url

    print(f"    [Baja confianza {prob:.0%} {mode}] Descartado: {best_title}")
    return None


def download_and_tag(url: str, output_stem: Path, title: str, artist: str, album: str) -> Path:
    ydl_opts = {
        "format": "bestaudio*/best",
        "outtmpl": f"{output_stem}.%(ext)s",
        "ffmpeg_location": FFMPEG_PATH,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 30,
        "retries": 5,
        "fragment_retries": 5,
        **get_cookie_opts(),
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "320",
        }],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    final_mp3 = output_stem.with_suffix(".mp3")
    try:
        tags = EasyID3(final_mp3)
    except ID3NoHeaderError:
        tags = EasyID3()

    tags["title"] = title
    tags["artist"] = artist
    tags["album"] = album
    tags.save(final_mp3)
    return final_mp3


def sync_playlists() -> None:
    print(f"Usando FFmpeg en: {FFMPEG_PATH}")
    cookie_opts = get_cookie_opts()
    if cookie_opts:
        print(f"Autenticacion YouTube activa: {list(cookie_opts.keys())[0]}")
    conn = init_db()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
        scope="playlist-read-private playlist-read-collaborative"
    ))

    playlists = sp.current_user_playlists()
    while playlists:
        for pl in playlists.get("items", []):
            if not pl:
                continue
            pl_name = pl["name"]
            pl_id = pl["id"]
            print(f"\nRevisando playlist: {pl_name}")

            results = sp.playlist_items(pl_id)
            while results:
                for entry in results.get("items", []):
                    track = entry.get("item") or entry.get("track")
                    if not track or not track.get("id"):
                        continue

                    if track.get("is_local"):
                        continue

                    track_id = track["id"]
                    if is_already_downloaded(conn, track_id):
                        continue

                    title = track.get("name") or "Sin título"
                    artists_list = [a["name"] for a in (track.get("artists") or []) if a and a.get("name")]
                    artist = ", ".join(artists_list) if artists_list else "Desconocido"
                    album = (track.get("album") or {}).get("name") or ""
                    duration_sec = (track.get("duration_ms") or 0) / 1000.0
                    safe_name = sanitize_filename(f"{artist} - {title}")

                    print(f"  Buscando: {artist} - {title}...")
                    try:
                        url = find_best_youtube_url(title, artist, duration_sec)
                        if not url:
                            print(f"    [Omitida] Sin coincidencia fiable. Guardada en {FAILED_LOG_PATH}")
                            log_failed_track(pl_name, artist, title, "Sin coincidencia fiable en YouTube")
                            continue

                        mp3_path = download_and_tag(url, OUTPUT_DIR / safe_name, title, artist, album)
                    except (DownloadError, Exception) as e:
                        print(f"    [Error tras 5 intentos] Guardada en {FAILED_LOG_PATH} y continúa la lista.")
                        log_failed_track(pl_name, artist, title, f"Fallo de descarga tras 5 intentos ({type(e).__name__})")
                        for leftover in OUTPUT_DIR.glob(f"{safe_name}.*"):
                            if leftover.suffix.lower() != ".mp3":
                                leftover.unlink(missing_ok=True)
                        continue

                    conn.execute(
                        "INSERT INTO downloaded_tracks (track_id, title, artist, playlist_name, file_path) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (track_id, title, artist, pl_name, str(mp3_path)),
                    )
                    conn.commit()
                    remove_from_failed_log(pl_name, artist, title)
                    print(f"    [OK] Guardada en {mp3_path}")
                    time.sleep(random.uniform(*DOWNLOAD_DELAY_RANGE_SEC))

                results = sp.next(results) if results.get("next") else None
        playlists = sp.next(playlists) if playlists.get("next") else None

    conn.close()
    if FAILED_LOG_PATH.exists():
        print(f"\nProceso terminado. Revisa las canciones pendientes en: {FAILED_LOG_PATH}")
    else:
        print("\nProceso terminado sin canciones pendientes.")


if __name__ == "__main__":
    sync_playlists()
