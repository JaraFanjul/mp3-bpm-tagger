"""
Asistente interactivo de Active Learning para resolver canciones no descargadas.
"""

import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio_ffmpeg
import spotipy
import yt_dlp
from dotenv import load_dotenv
from mutagen.easyid3 import EasyID3
from mutagen.id3 import ID3NoHeaderError
from spotipy.oauth2 import SpotifyOAuth

from ml_matcher import (
    DB_PATH,
    init_ml_tables,
    save_feedback,
    score_candidates,
    train_and_evaluate_model,
)

FAILED_LOG = Path("sync_spotify/canciones_no_descargadas.txt")
COOKIES_FILE = Path("sync_spotify/cookies.txt")
OUTPUT_DIR = Path("musica_desordenada")


def _get_cookie_opts() -> Dict[str, Any]:
    if COOKIES_FILE.exists():
        return {"cookiefile": str(COOKIES_FILE)}
    browser = os.getenv("YT_COOKIES_BROWSER", "").strip()
    if browser:
        return {"cookiesfrombrowser": (browser,)}
    return {}


def _format_mmss(seconds: float) -> str:
    if not seconds or seconds <= 0:
        return "??:??"
    total = int(round(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def _sanitize_filename(name: str) -> str:
    return re.sub(r"[\\/*?:<>|]", "_", name).replace(chr(34), "_").strip()


def _get_spotify_client() -> Optional[spotipy.Spotify]:
    load_dotenv()
    if not os.getenv("SPOTIPY_CLIENT_ID"):
        return None
    try:
        auth = SpotifyOAuth(scope="playlist-read-private playlist-read-collaborative")
        return spotipy.Spotify(auth_manager=auth)
    except Exception as exc:
        print(f"[Aviso] No se pudo conectar con Spotify API ({exc}). Se usara busqueda por texto.")
        return None


def _parse_failed_line(line: str) -> Tuple[str, str]:
    clean = line.split("|")[0].strip()
    clean = re.sub(r"\s*\[.*?\]\s*$", "", clean).strip()
    if " - " in clean:
        artist, title = clean.split(" - ", 1)
        return artist.strip(), title.strip()
    return "", clean


def _enrich_with_spotify(
    sp: Optional[spotipy.Spotify],
    artist: str,
    title: str,
) -> Dict[str, Any]:
    query = f"{artist} - {title}" if artist else title
    info = {
        "track_id": f"manual:{query}",
        "artist": artist or "Desconocido",
        "title": title,
        "album": "",
        "duration_sec": 0.0,
        "query": query,
    }
    if sp is None:
        return info
    try:
        first_artist = artist.split(",")[0] if artist else ""
        search_q = f"track:{title} artist:{first_artist}" if first_artist else title
        res = sp.search(q=search_q, type="track", limit=1)
        items = (res.get("tracks") or {}).get("items") or []
        if not items:
            res = sp.search(q=query, type="track", limit=1)
            items = (res.get("tracks") or {}).get("items") or []
        if items:
            t = items[0]
            artists = [a["name"] for a in (t.get("artists") or []) if a and a.get("name")]
            info["track_id"] = t.get("id") or info["track_id"]
            info["artist"] = ", ".join(artists) if artists else info["artist"]
            info["title"] = t.get("name") or info["title"]
            info["album"] = (t.get("album") or {}).get("name") or ""
            info["duration_sec"] = (t.get("duration_ms") or 0) / 1000.0
    except Exception:
        pass
    return info


def _search_youtube_candidates(query: str, limit: int = 6) -> List[Dict[str, Any]]:
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "ignoreerrors": True,
        "socket_timeout": 15,
        **_get_cookie_opts(),
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        data = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)
    entries = (data or {}).get("entries") or []
    return [e for e in entries if e]


def _download_selected_candidate(candidate: Dict[str, Any], meta: Dict[str, Any]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    artist_name = meta["artist"]
    track_title = meta["title"]
    base_name = _sanitize_filename(f"{artist_name} - {track_title}")
    out_template = str(OUTPUT_DIR / f"{base_name}.%(ext)s")
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    url = candidate.get("webpage_url") or candidate.get("url")

    ydl_opts = {
        "format": "bestaudio*/best",
        "outtmpl": out_template,
        "ffmpeg_location": ffmpeg_bin,
        "quiet": True,
        "no_warnings": True,
        **_get_cookie_opts(),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "320",
            }
        ],
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    mp3_path = OUTPUT_DIR / f"{base_name}.mp3"
    if mp3_path.exists():
        try:
            tags = EasyID3(mp3_path)
        except ID3NoHeaderError:
            tags = EasyID3()
        tags["title"] = meta["title"]
        tags["artist"] = meta["artist"]
        if meta["album"]:
            tags["album"] = meta["album"]
        tags.save(mp3_path)
    return mp3_path


def _register_download_in_db(meta: Dict[str, Any], mp3_path: Path) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS downloaded_tracks (
                track_id TEXT PRIMARY KEY,
                title TEXT,
                artist TEXT,
                file_path TEXT
            )
            """
        )
        cols = [row[1] for row in conn.execute("PRAGMA table_info(downloaded_tracks)").fetchall()]
        if "title" in cols and "artist" in cols and "file_path" in cols:
            conn.execute(
                "INSERT OR REPLACE INTO downloaded_tracks (track_id, title, artist, file_path) VALUES (?, ?, ?, ?)",
                (meta["track_id"], meta["title"], meta["artist"], str(mp3_path)),
            )
        elif "file_path" in cols:
            conn.execute(
                "INSERT OR REPLACE INTO downloaded_tracks (track_id, file_path) VALUES (?, ?)",
                (meta["track_id"], str(mp3_path)),
            )
        else:
            conn.execute(
                "INSERT OR REPLACE INTO downloaded_tracks (track_id) VALUES (?)",
                (meta["track_id"],),
            )
        conn.commit()


def run_interactive_session() -> None:
    init_ml_tables()
    load_dotenv()
    if not FAILED_LOG.exists():
        print(f"No se encontro {FAILED_LOG}.")
        return

    raw_lines = [l.strip() for l in FAILED_LOG.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not raw_lines:
        print("No hay canciones pendientes en canciones_no_descargadas.txt.")
        return

    sp = _get_spotify_client()
    remaining_lines = list(raw_lines)
    resolved_count = 0

    print(f"\nIniciando sesion supervisada ({len(raw_lines)} canciones pendientes)...")
    for idx, line in enumerate(raw_lines, start=1):
        artist, title = _parse_failed_line(line)
        meta = _enrich_with_spotify(sp, artist, title)
        m_artist = meta["artist"]
        m_title = meta["title"]
        dur_str = _format_mmss(meta["duration_sec"])
        search_str = f"{m_artist} - {m_title}"

        print("\n============================================================")
        print(f"[{idx}/{len(raw_lines)}] Spotify: {search_str} ({dur_str})")
        print("Buscando mejores candidatos en YouTube...")

        candidates = _search_youtube_candidates(search_str, limit=6)
        ranked = score_candidates(candidates, meta["artist"], meta["title"], meta["duration_sec"])[:3]

        if not ranked:
            print("  Sin resultados en YouTube. Saltando...")
            continue

        print("------------------------------------------------------------")
        for opt_idx, (cand, feat, prob, mode) in enumerate(ranked, start=1):
            yt_title = cand.get("title") or "Sin titulo"
            yt_chan = cand.get("channel") or cand.get("uploader") or "Desconocido"
            yt_dur = _format_mmss(cand.get("duration") or 0)
            tag = " [Extended]" if feat["is_extended_mix"] == 1.0 else ""
            print(f"  [{opt_idx}] ({prob:.0%} {mode}){tag} {yt_title}")
            print(f"      Canal: {yt_chan} | Duracion: {yt_dur}")
        print("------------------------------------------------------------")

        while True:
            choice = input("Elige [1-3] descargar | [0] ninguno vale | [s] saltar | [q] entrenar y salir: ").strip().lower()
            if choice in ("1", "2", "3") and int(choice) <= len(ranked):
                sel_idx = int(choice) - 1
                chosen_cand = ranked[sel_idx][0]
                print("Descargando y etiquetando MP3 320 kbps...")
                try:
                    mp3_path = _download_selected_candidate(chosen_cand, meta)
                    _register_download_in_db(meta, mp3_path)
                    save_feedback(meta["track_id"], search_str, ranked, sel_idx)
                    if line in remaining_lines:
                        remaining_lines.remove(line)
                        FAILED_LOG.write_text("\n".join(remaining_lines) + ("\n" if remaining_lines else ""), encoding="utf-8")
                    resolved_count += 1
                    print(f"[OK] Guardada en {mp3_path} y registrada para entrenamiento.")
                except Exception as exc:
                    print(f"[Error descarga] {exc}")
                break
            if choice == "0":
                save_feedback(meta["track_id"], search_str, ranked, None)
                print("[Registrado] Los 3 candidatos se han guardado como ejemplos negativos (0).")
                break
            if choice == "s":
                break
            if choice == "q":
                print(f"\nSesion finalizada. Canciones rescatadas: {resolved_count}")
                train_and_evaluate_model()
                return
            print("Opcion no valida. Usa 1, 2, 3, 0, s o q.")

    print(f"\nLista completada. Canciones rescatadas: {resolved_count}")
    train_and_evaluate_model()


if __name__ == "__main__":
    run_interactive_session()

