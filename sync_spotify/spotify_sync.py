import os
import re
import sqlite3
from pathlib import Path
from dotenv import load_dotenv
import spotipy
from spotipy.oauth2 import SpotifyOAuth
import yt_dlp
from mutagen.easyid3 import EasyID3
from mutagen.id3 import ID3NoHeaderError

load_dotenv()

OUTPUT_DIR = Path("inbox_canciones")
DB_PATH = Path("sync_spotify/sync_history.db")
DURATION_TOLERANCE_SEC = 4
BANNED_KEYWORDS = ("live", "cover", "sped up", "slowed", "nightcore", "karaoke")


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


def sanitize_filename(name: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "", name).strip()


def find_best_youtube_url(title: str, artist: str, target_duration_sec: float) -> str | None:
    query = f"ytsearch5:{artist} - {title} audio"
    search_opts = {"quiet": True, "no_warnings": True, "extract_flat": False}
    title_lower = title.lower()

    with yt_dlp.YoutubeDL(search_opts) as ydl:
        info = ydl.extract_info(query, download=False)
        entries = info.get("entries", []) if info else []

        for entry in entries:
            if not entry:
                continue
            yt_title = (entry.get("title") or "").lower()
            yt_duration = entry.get("duration")

            if any(bad in yt_title and bad not in title_lower for bad in BANNED_KEYWORDS):
                continue

            if yt_duration and abs(yt_duration - target_duration_sec) <= DURATION_TOLERANCE_SEC:
                return entry.get("webpage_url")

    return None


def download_and_tag(url: str, output_stem: Path, title: str, artist: str, album: str) -> Path:
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": f"{output_stem}.%(ext)s",
        "quiet": True,
        "no_warnings": True,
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


def sync_playlists():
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

                    track_id = track["id"]
                    if is_already_downloaded(conn, track_id):
                        continue

                    title = track["name"]
                    artist = ", ".join(a["name"] for a in track.get("artists", []))
                    album = track.get("album", {}).get("name", "")
                    duration_sec = track.get("duration_ms", 0) / 1000.0

                    print(f"  Buscando: {artist} - {title}...")
                    url = find_best_youtube_url(title, artist, duration_sec)
                    if not url:
                        print("    [Omitida] No se encontró coincidencia fiable de duración.")
                        continue

                    safe_name = sanitize_filename(f"{artist} - {title}")
                    mp3_path = download_and_tag(url, OUTPUT_DIR / safe_name, title, artist, album)

                    conn.execute(
                        "INSERT INTO downloaded_tracks (track_id, title, artist, playlist_name, file_path) VALUES (?, ?, ?, ?, ?)",
                        (track_id, title, artist, pl_name, str(mp3_path)),
                    )
                    conn.commit()
                    print(f"    [OK] Guardada en {mp3_path}")

                results = sp.next(results) if results.get("next") else None
        playlists = sp.next(playlists) if playlists.get("next") else None

    conn.close()


if __name__ == "__main__":
    sync_playlists()
