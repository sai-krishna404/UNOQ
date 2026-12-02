"""
music_cache.py — Persistent JSON cache for YouTube search results and stream URLs.
Survives UNOQ restarts.
"""

import json
import os
import threading
import time
import atexit
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, List
from dataclasses import dataclass, asdict


CACHE_DIR = Path(os.path.expanduser("~/.unoq/music_cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEARCH_CACHE_FILE = CACHE_DIR / "search_cache.json"
STREAM_CACHE_FILE = CACHE_DIR / "stream_cache.json"

SEARCH_CACHE_MAX_ENTRIES = 600
STREAM_URL_TTL = 3600  # 1 hour (YouTube URLs typically last 2-6 hours)


@dataclass
class CachedTrack:
    url: str
    video_id: str
    title: str
    artist: str
    duration: int
    thumbnail: Optional[str] = None

    def to_track(self):
        """Convert to youtube_client.Track-compatible dict."""
        return {
            "url": self.url,
            "video_id": self.video_id,
            "title": self.title,
            "artist": self.artist,
            "duration": self.duration,
            "thumbnail": self.thumbnail,
        }


class MusicCache:
    """Thread-safe persistent JSON cache for music data."""

    def __init__(self):
        self._lock = threading.RLock()
        self._search_cache: OrderedDict[str, CachedTrack] = OrderedDict()
        self._stream_cache: Dict[str, tuple] = {}  # video_id -> (url, expires_at)
        self._load()

        # Debounced save state
        self._search_dirty = False
        self._stream_dirty = False
        self._search_timer: Optional[threading.Timer] = None
        self._stream_timer: Optional[threading.Timer] = None
        self._SAVE_DELAY = 2.0  # seconds

        atexit.register(self.flush)

    def flush(self):
        """Flush dirty caches to disk immediately. Call on shutdown."""
        self._flush_search()
        self._flush_stream()

    def _load(self):
        """Load both caches from disk."""
        # Search cache
        if SEARCH_CACHE_FILE.exists():
            try:
                with open(SEARCH_CACHE_FILE, "r") as f:
                    data = json.load(f)
                    for k, v in data.items():
                        self._search_cache[k] = CachedTrack(**v)
                print(f"[MusicCache] Loaded {len(self._search_cache)} search entries")
            except Exception as e:
                print(f"[MusicCache] Failed to load search cache: {e}")

        # Stream cache
        if STREAM_CACHE_FILE.exists():
            try:
                with open(STREAM_CACHE_FILE, "r") as f:
                    data = json.load(f)
                    now = time.time()
                    for k, v in data.items():
                        url, expires = v
                        if expires > now:
                            self._stream_cache[k] = (url, expires)
                print(f"[MusicCache] Loaded {len(self._stream_cache)} stream URLs")
            except Exception as e:
                print(f"[MusicCache] Failed to load stream cache: {e}")

    def _save_search(self):
        """Persist search cache to disk (LRU trimmed, atomic write)."""
        try:
            # Trim to max entries (keep most recent)
            if len(self._search_cache) > SEARCH_CACHE_MAX_ENTRIES:
                # Dict preserves insertion order in Python 3.7+
                keys_to_remove = list(self._search_cache.keys())[:-SEARCH_CACHE_MAX_ENTRIES]
                for k in keys_to_remove:
                    del self._search_cache[k]

            data = {k: asdict(v) for k, v in self._search_cache.items()}
            tmp_path = str(SEARCH_CACHE_FILE) + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(data, f)
            os.replace(tmp_path, str(SEARCH_CACHE_FILE))
        except Exception as e:
            print(f"[MusicCache] Failed to save search cache: {e}")

    def _save_stream(self):
        """Persist stream cache to disk (atomic write)."""
        try:
            data = {k: list(v) for k, v in self._stream_cache.items()}
            tmp_path = str(STREAM_CACHE_FILE) + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(data, f)
            os.replace(tmp_path, str(STREAM_CACHE_FILE))
        except Exception as e:
            print(f"[MusicCache] Failed to save stream cache: {e}")

    def _debounced_save_search(self):
        """Debounced save: batch multiple rapid mutations into one disk write."""
        with self._lock:
            self._search_dirty = True
            if self._search_timer is not None:
                self._search_timer.cancel()
            self._search_timer = threading.Timer(self._SAVE_DELAY, self._flush_search)
            self._search_timer.daemon = True
            self._search_timer.start()

    def _flush_search(self):
        with self._lock:
            if self._search_dirty:
                self._search_dirty = False
                self._save_search()

    def _debounced_save_stream(self):
        """Debounced save: batch multiple rapid mutations into one disk write."""
        with self._lock:
            self._stream_dirty = True
            if self._stream_timer is not None:
                self._stream_timer.cancel()
            self._stream_timer = threading.Timer(self._SAVE_DELAY, self._flush_stream)
            self._stream_timer.daemon = True
            self._stream_timer.start()

    def _flush_stream(self):
        with self._lock:
            if self._stream_dirty:
                self._stream_dirty = False
                self._save_stream()

    # ──────────────────────────────────────────────────────────────────────────
    # Search Cache
    # ──────────────────────────────────────────────────────────────────────────

    def get_search(self, query: str) -> Optional[CachedTrack]:
        """Get cached track for normalized query (LRU: moves to end on hit)."""
        normalized = query.lower().strip()
        with self._lock:
            track = self._search_cache.get(normalized)
            if track is not None:
                self._search_cache.move_to_end(normalized)
            return track

    def set_search(self, query: str, track_data: dict):
        """Cache a search result."""
        normalized = query.lower().strip()
        track = CachedTrack(
            url=track_data.get("url", ""),
            video_id=track_data.get("video_id", ""),
            title=track_data.get("title", ""),
            artist=track_data.get("artist", ""),
            duration=track_data.get("duration", 0),
            thumbnail=track_data.get("thumbnail"),
        )
        with self._lock:
            self._search_cache[normalized] = track
        self._debounced_save_search()

    # ──────────────────────────────────────────────────────────────────────────
    # Stream URL Cache
    # ──────────────────────────────────────────────────────────────────────────

    def get_stream(self, video_id: str) -> Optional[str]:
        """Get cached stream URL if not expired."""
        now = time.time()
        with self._lock:
            cached = self._stream_cache.get(video_id)
            if cached and cached[1] > now:
                return cached[0]
            elif cached:
                # Expired - remove
                del self._stream_cache[video_id]
        return None

    def set_stream(self, video_id: str, url: str):
        """Cache a stream URL with TTL."""
        expires = time.time() + STREAM_URL_TTL
        with self._lock:
            self._stream_cache[video_id] = (url, expires)
        self._debounced_save_stream()

    def invalidate_stream(self, video_id: str):
        """Remove a cached stream URL (e.g. on 403 error)."""
        with self._lock:
            if video_id in self._stream_cache:
                del self._stream_cache[video_id]
        self._debounced_save_stream()

    def clear_expired_streams(self):
        """Remove expired stream URLs."""
        now = time.time()
        with self._lock:
            expired = [k for k, v in self._stream_cache.items() if v[1] <= now]
            for k in expired:
                del self._stream_cache[k]
            if expired:
                self._save_stream()


# Global instance
_music_cache: Optional[MusicCache] = None
_cache_lock = threading.Lock()


def get_music_cache() -> MusicCache:
    global _music_cache
    with _cache_lock:
        if _music_cache is None:
            _music_cache = MusicCache()
        return _music_cache