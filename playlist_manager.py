"""
playlist_manager.py — Persistent playlist CRUD for UNOT.

Stores playlists as JSON at ~/.unoq/playlists/playlists.json.
Thread-safe, auto-saves on every mutation, atomic writes.
"""

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


PLAYLIST_DIR = Path(os.path.expanduser("~/.unoq/playlists"))
PLAYLIST_DIR.mkdir(parents=True, exist_ok=True)
PLAYLIST_FILE = PLAYLIST_DIR / "playlists.json"


class PlaylistManager:
    """Thread-safe persistent playlist storage."""

    def __init__(self):
        self._lock = threading.RLock()
        self._playlists: Dict[str, List[dict]] = {}
        self._load()

    def _load(self):
        if PLAYLIST_FILE.exists():
            try:
                with open(PLAYLIST_FILE, "r") as f:
                    self._playlists = json.load(f)
                total = sum(len(v) for v in self._playlists.values())
                print(f"[PlaylistManager] Loaded {len(self._playlists)} playlists ({total} tracks)")
            except Exception as e:
                print(f"[PlaylistManager] Failed to load: {e}")
                self._playlists = {}

    def _save(self):
        """Atomic write: write to temp file, then os.replace."""
        try:
            tmp_path = str(PLAYLIST_FILE) + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(self._playlists, f, indent=2)
            os.replace(tmp_path, str(PLAYLIST_FILE))
        except Exception as e:
            print(f"[PlaylistManager] Failed to save: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # CRUD
    # ──────────────────────────────────────────────────────────────────────────

    def create_playlist(self, name: str) -> bool:
        """Create a new empty playlist. Returns False if already exists."""
        name = name.strip()
        with self._lock:
            if name.lower() in {k.lower() for k in self._playlists}:
                print(f"[PlaylistManager] Playlist '{name}' already exists")
                return False
            self._playlists[name] = []
            self._save()
            print(f"[PlaylistManager] Created playlist '{name}'")
            return True

    def delete_playlist(self, name: str) -> bool:
        """Delete a playlist by name. Returns False if not found."""
        with self._lock:
            key = self._find_key_locked(name)
            if key is None:
                print(f"[PlaylistManager] Playlist '{name}' not found")
                return False
            del self._playlists[key]
            self._save()
            print(f"[PlaylistManager] Deleted playlist '{key}'")
            return True

    def rename_playlist(self, old_name: str, new_name: str) -> bool:
        """Rename a playlist. Returns False if old not found or new already exists."""
        with self._lock:
            key = self._find_key_locked(old_name)
            if key is None:
                print(f"[PlaylistManager] Playlist '{old_name}' not found")
                return False
            new_key = new_name.strip()
            # Check new name doesn't conflict (same name is OK)
            existing = self._find_key_locked(new_key)
            if existing is not None and key.lower() != new_key.lower():
                print(f"[PlaylistManager] Playlist '{new_key}' already exists")
                return False
            tracks = self._playlists.pop(key)
            self._playlists[new_key] = tracks
            self._save()
            print(f"[PlaylistManager] Renamed '{key}' -> '{new_key}'")
            return True

    def list_playlists(self) -> Dict[str, int]:
        """Return {name: track_count} for all playlists."""
        with self._lock:
            return {name: len(tracks) for name, tracks in self._playlists.items()}

    def get_playlist(self, name: str) -> Optional[List[dict]]:
        """Get tracks for a playlist. Returns None if not found."""
        with self._lock:
            key = self._find_key_locked(name)
            if key is None:
                return None
            return list(self._playlists[key])

    def add_song(self, playlist_name: str, track_data: dict) -> str:
        """Add a track to a playlist. Creates playlist if it doesn't exist.
        Returns: 'added', 'duplicate', or 'created' (if playlist was auto-created)."""
        created = False
        with self._lock:
            key = self._find_key_locked(playlist_name)
            if key is None:
                key = playlist_name.strip()
                self._playlists[key] = []
                created = True
                print(f"[PlaylistManager] Auto-created playlist '{key}'")

            # Deduplicate by video_id first, then by title+artist
            vid = track_data.get("video_id", "")
            title = track_data.get("title", "").lower().strip()
            artist = track_data.get("artist", "").lower().strip()
            for t in self._playlists[key]:
                t_vid = t.get("video_id", "")
                t_title = t.get("title", "").lower().strip()
                t_artist = t.get("artist", "").lower().strip()
                if vid and t_vid and vid == t_vid:
                    print(f"[PlaylistManager] Song already in '{key}' (video_id match)")
                    return "duplicate"
                if title and t_title and title == t_title and artist and t_artist and artist == t_artist:
                    print(f"[PlaylistManager] Song already in '{key}' (title+artist match)")
                    return "duplicate"

            self._playlists[key].append({
                "title": track_data.get("title", "Unknown"),
                "artist": track_data.get("artist", "Unknown"),
                "video_id": vid,
                "url": track_data.get("url", ""),
                "duration": track_data.get("duration", 0),
                "thumbnail": track_data.get("thumbnail"),
            })
            self._save()
            print(f"[PlaylistManager] Added '{track_data.get('title')}' to '{key}' ({len(self._playlists[key])} tracks)")
            return "created" if created else "added"

    def remove_song(self, playlist_name: str, song_title: str) -> bool:
        """Remove a song from a playlist by exact title match."""
        with self._lock:
            key = self._find_key_locked(playlist_name)
            if key is None:
                print(f"[PlaylistManager] Playlist '{playlist_name}' not found")
                return False

            before = len(self._playlists[key])
            target = song_title.lower().strip()
            self._playlists[key] = [
                t for t in self._playlists[key]
                if t["title"].lower().strip() != target
            ]
            removed = before - len(self._playlists[key])
            if removed:
                self._save()
                print(f"[PlaylistManager] Removed {removed} track(s) from '{key}'")
                return True
            print(f"[PlaylistManager] Song '{song_title}' not found in '{key}'")
            return False

    # ──────────────────────────────────────────────────────────────────────────
    # Lookup helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _find_key_locked(self, name: str) -> Optional[str]:
        """Case-insensitive lookup. MUST be called with self._lock held."""
        name_lower = name.strip().lower()
        for key in self._playlists:
            if key.lower() == name_lower:
                return key
        return None

    def playlist_exists(self, name: str) -> bool:
        with self._lock:
            return self._find_key_locked(name) is not None

    def get_playlist_names(self) -> List[str]:
        """Return all playlist names (exact case)."""
        with self._lock:
            return list(self._playlists.keys())


# Global instance
_manager: Optional[PlaylistManager] = None
_manager_lock = threading.Lock()


def get_playlist_manager() -> PlaylistManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = PlaylistManager()
        return _manager
