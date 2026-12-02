"""
music_player.py — Provider-agnostic public interface for music playback.

This is the ONLY module brain.py imports. It delegates to the active backend
(currently YouTubePlayer). Future providers (Spotify, Apple Music, Local)
can be swapped here without changing brain.py.
"""

import os
import re
import sys
import threading
import random
import time
from pathlib import Path
from typing import Optional, Dict, Any, List

# Ensure venv tools (yt-dlp) are on PATH even under systemd / adb shells.
_venv_bin = str(Path(sys.prefix) / "bin")
if _venv_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _venv_bin + os.pathsep + os.environ.get("PATH", "")

# ──────────────────────────────────────────────────────────────────────────────
# Playlist Playback State
# ──────────────────────────────────────────────────────────────────────────────

class PlaylistPlaybackState:
    """Tracks current position within a playlist for next/previous navigation."""

    def __init__(self, playlist_name: str, tracks: List[dict], repeat_mode: str = None,
                 start_index: int = 0):
        self.playlist_name = playlist_name
        self.tracks = list(tracks)
        self.current_index = start_index
        self.repeat_mode = repeat_mode or "off"
        self._generation = 0
        self._pause_event = threading.Event()  # set = paused, clear = playing

        # Build shuffle order if needed
        if self.repeat_mode == "shuffle":
            self._shuffled_indices = list(range(len(self.tracks)))
            random.shuffle(self._shuffled_indices)
        else:
            self._shuffled_indices = None

    def current_track(self) -> Optional[dict]:
        if self._shuffled_indices is not None:
            if 0 <= self.current_index < len(self._shuffled_indices):
                return self.tracks[self._shuffled_indices[self.current_index]]
            return None
        if 0 <= self.current_index < len(self.tracks):
            return self.tracks[self.current_index]
        return None

    def next_track(self) -> Optional[dict]:
        next_idx = self.current_index + 1
        if self._shuffled_indices is not None:
            if next_idx < len(self._shuffled_indices):
                self.current_index = next_idx
                return self.current_track()
            elif self.repeat_mode == "shuffle":
                last_pos = self._shuffled_indices[-1]
                random.shuffle(self._shuffled_indices)
                if self._shuffled_indices[0] == last_pos and len(self._shuffled_indices) > 1:
                    self._shuffled_indices[0], self._shuffled_indices[1] = \
                        self._shuffled_indices[1], self._shuffled_indices[0]
                self.current_index = 0
                return self.current_track()
            return None
        else:
            if next_idx < len(self.tracks):
                self.current_index = next_idx
                return self.current_track()
            elif self.repeat_mode == "track":
                return self.current_track()
            return None

    def prev_track(self) -> Optional[dict]:
        prev_idx = self.current_index - 1
        if self._shuffled_indices is not None:
            if prev_idx >= 0:
                self.current_index = prev_idx
                return self.current_track()
            return None
        else:
            if prev_idx >= 0:
                self.current_index = prev_idx
                return self.current_track()
            return None

    def cancel(self):
        self._generation += 1

    def is_cancelled(self, generation: int = None) -> bool:
        if generation is not None:
            return self._generation != generation
        return False

    def is_done(self) -> bool:
        if self._shuffled_indices is not None:
            return self.current_index >= len(self._shuffled_indices)
        return self.current_index >= len(self.tracks)


_playlist_state: Optional[PlaylistPlaybackState] = None
_playlist_state_lock = threading.Lock()

# Serializes track transitions so user "next/previous" and the auto-advance
# thread can never advance the playlist index twice in a race.
_advance_lock = threading.Lock()

# Persistent context for "continue my playlist" after timeout/stop
_playlist_context: Optional[dict] = None
_playlist_context_lock = threading.Lock()

PLAYLIST_TIMEOUT_SEC = 300  # 5 minutes


def _get_playlist_state() -> Optional[PlaylistPlaybackState]:
    with _playlist_state_lock:
        return _playlist_state


def _set_playlist_state(state: Optional[PlaylistPlaybackState]):
    global _playlist_state
    with _playlist_state_lock:
        _playlist_state = state


def _save_playlist_context(state: PlaylistPlaybackState):
    """Save playlist context for 'continue my playlist' after timeout/stop."""
    global _playlist_context
    with _playlist_context_lock:
        _playlist_context = {
            "name": state.playlist_name,
            "tracks": state.tracks,
            "current_index": state.current_index,
            "repeat_mode": state.repeat_mode,
            "pause_time": time.time(),
        }
        print(f"[music_player] Saved playlist context: '{state.playlist_name}' at index {state.current_index}")


def _get_playlist_context() -> Optional[dict]:
    """Get saved playlist context. Returns None if expired (>5 min)."""
    global _playlist_context
    with _playlist_context_lock:
        if _playlist_context is None:
            return None
        if time.time() - _playlist_context["pause_time"] > PLAYLIST_TIMEOUT_SEC:
            print("[music_player] Playlist context expired (>5 min)")
            _playlist_context = None
            return None
        return _playlist_context


def _clear_playlist_context():
    global _playlist_context
    with _playlist_context_lock:
        _playlist_context = None


def is_playlist_active() -> bool:
    state = _get_playlist_state()
    return state is not None and not state.is_done()


def _wait_playback_start(player, timeout: float = 20.0) -> bool:
    """Wait until real audio has begun flowing for the current track.

    Returns True once the backend reports first audio, False if playback
    stopped (or failed to start) before that. Guards the auto-advance loop
    against cascading through a playlist when tracks fail to start."""
    playback = getattr(player, "_playback", None)
    event = getattr(playback, "_first_audio_event", None)
    if event is None:
        time.sleep(1.5)
        return player.is_playing()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not player.is_playing():
            return False
        if event.is_set():
            return True
        time.sleep(0.15)
    return False


# ──────────────────────────────────────────────────────────────────────────────
# Backend Selection & Lazy Initialization
# ──────────────────────────────────────────────────────────────────────────────

_player = None
_player_lock = threading.Lock()
_backend = "youtube"


def _get_player():
    global _player
    with _player_lock:
        if _player is None:
            _player = _create_player()
        return _player


def _create_player():
    if _backend == "youtube":
        from youtube_player import YouTubePlayer
        from youtube_client import get_youtube_client
        from audio_processing import get_audio_processor
        client = get_youtube_client()
        return YouTubePlayer(client, audio_processor=get_audio_processor())
    else:
        raise RuntimeError(f"Unknown backend: {_backend}")


def set_backend(name: str):
    global _player, _backend
    with _player_lock:
        _backend = name
        _player = None


def get_backend_name() -> str:
    return _backend


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────


def play_track(song_title: str, repeat: bool = False) -> None:
    """Play a track by search query."""
    player = _get_player()
    player.play_song(song_title)
    if repeat:
        player.set_repeat("track")


def play_track_direct(track_data: dict) -> None:
    """Play a track directly by its stored data (video_id), bypassing search."""
    player = _get_player()
    player.play_track_direct(track_data)


def handle(result: dict) -> str:
    """
    Handle music intent from brain.py.
    Returns a status string for TTS feedback.
    """
    action = result["slots"].get("action") or "play"
    song = result["slots"].get("song_name")
    playlist_name = result["slots"].get("playlist_name")

    try:
        # ── Playlist management actions ──────────────────────────────────
        if action in ("create_playlist", "delete_playlist", "rename_playlist",
                       "add_to_playlist", "remove_from_playlist", "list_playlists",
                       "play_playlist", "play_playlist_repeat",
                       "exit_playlist", "continue_playlist"):
            return _handle_playlist_action(action, song, playlist_name, result)

        # ── Standard playback actions ────────────────────────────────────
        player = _get_player()

        if action == "play":
            if song:
                # Playing a specific song → exit playlist context
                state = _get_playlist_state()
                if state:
                    state.cancel()
                    _save_playlist_context(state)
                    _set_playlist_state(None)
                play_track(song)
            else:
                # "play" with no song → resume playlist if active, else resume player
                state = _get_playlist_state()
                if state:
                    if state._pause_event.is_set():
                        return _do_playlist_resume()
                    # Already playing, nothing to do
                else:
                    player.resume()

        elif action == "pause":
            if _do_playlist_pause():
                return "playlist_paused"
            player.pause()

        elif action == "stop":
            if _do_playlist_stop():
                return "playlist_stopped"
            player.stop()

        elif action == "next" or action == "skip":
            if playlist_next():
                return "playlist_next"
            from intent import get_context
            ctx = get_context()
            music_ctx = ctx.get_music_context()
            player.play_next(music_ctx["last_query"] or "", music_ctx["played_songs"])

        elif action == "previous":
            if playlist_prev():
                return "playlist_prev"
            from intent import get_context
            ctx = get_context()
            music_ctx = ctx.get_music_context()
            player.play_previous(music_ctx["played_songs"])

        elif action == "resume" or action == "continue":
            if _do_playlist_resume():
                return "playlist_resumed"
            player.resume()

        elif action == "repeat":
            if song:
                play_track(song, repeat=True)
            else:
                current = player.get_current_track()
                if current:
                    player.set_repeat("track")
                else:
                    print("No track to repeat.")

        elif action == "repeat_off":
            player.set_repeat("off")

        else:
            print(f"[music_player] No handler for action: {action}")

    except Exception as e:
        print(f"[music_player] Playback error: {e}")
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Playlist Pause / Resume / Stop
# ──────────────────────────────────────────────────────────────────────────────

def _do_playlist_pause() -> bool:
    """Pause within a playlist. Returns True if a playlist was paused."""
    state = _get_playlist_state()
    if state is None or not is_playing():
        return False
    state._pause_event.set()
    _save_playlist_context(state)
    _get_player().pause()
    print(f"[music_player] Playlist paused: '{state.playlist_name}' at track {state.current_index + 1}")
    return True


def _do_playlist_resume() -> bool:
    """Resume a paused playlist. Returns True if a playlist was resumed."""
    state = _get_playlist_state()
    if state is None or not state._pause_event.is_set():
        return False
    state.cancel()
    _get_player().resume()
    state._pause_event.clear()
    _start_auto_advance(state)
    print(f"[music_player] Playlist resumed: '{state.playlist_name}' at track {state.current_index + 1}")
    return True


def _do_playlist_stop() -> bool:
    """Stop playlist and save context. Returns True if a playlist was stopped."""
    state = _get_playlist_state()
    if state is None:
        return False
    state.cancel()
    _save_playlist_context(state)
    _set_playlist_state(None)
    _get_player().stop()
    print(f"[music_player] Playlist stopped: '{state.playlist_name}' (context saved)")
    return True


def exit_playlist() -> bool:
    """Exit playlist context. Stops playback and saves context."""
    state = _get_playlist_state()
    if state is None:
        return False
    state.cancel()
    _save_playlist_context(state)
    _set_playlist_state(None)
    _get_player().stop()
    print(f"[music_player] Exited playlist: '{state.playlist_name}'")
    return True


def continue_playlist() -> bool:
    """Continue a previously stopped/expired playlist from saved context."""
    ctx = _get_playlist_context()
    if ctx is None:
        print("[music_player] No playlist context to continue")
        return False
    print(f"[music_player] Continuing playlist '{ctx['name']}' from track {ctx['current_index'] + 1}")
    return play_playlist_tracks(
        ctx["name"],
        repeat_mode=ctx.get("repeat_mode"),
        start_index=ctx.get("current_index", 0),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Playlist Operations
# ──────────────────────────────────────────────────────────────────────────────

def play_playlist_tracks(playlist_name: str, repeat_mode: str = None,
                         start_index: int = 0) -> bool:
    """Play all tracks in a playlist sequentially."""
    from playlist_manager import get_playlist_manager
    mgr = get_playlist_manager()
    tracks = mgr.get_playlist(playlist_name)
    if not tracks:
        print(f"[music_player] Playlist '{playlist_name}' not found or empty")
        return False

    # Cancel any existing playlist playback
    old_state = _get_playlist_state()
    if old_state:
        old_state.cancel()

    _clear_playlist_context()
    print(f"[music_player] Playing playlist '{playlist_name}' ({len(tracks)} tracks)")

    state = PlaylistPlaybackState(playlist_name, tracks, repeat_mode, start_index=start_index)
    _set_playlist_state(state)

    player = _get_player()
    player.set_repeat("off")

    first = state.current_track()
    print(f"[music_player] Playlist playing: {first['title']} ({state.current_index + 1}/{len(tracks)})")
    play_track_direct(first)

    _start_auto_advance(state)
    return True


def _start_auto_advance(state: PlaylistPlaybackState):
    """Start the auto-advance thread for a playlist state."""
    gen = state._generation
    _prefetched_done = threading.Event()

    def _prefetch_next_track():
        """Background: extract and cache stream URL for next track."""
        try:
            next_idx = state.current_index + 1
            if state._shuffled_indices is not None:
                if next_idx >= len(state._shuffled_indices):
                    return
                next_t = state.tracks[state._shuffled_indices[next_idx]]
            else:
                if next_idx >= len(state.tracks):
                    return
                next_t = state.tracks[next_idx]
            video_id = next_t.get("video_id", "")
            url = next_t.get("url", "")
            if video_id and url:
                from music_cache import get_music_cache
                import subprocess
                result = subprocess.run(
                    ["yt-dlp", "--no-warnings", "--no-check-certificates",
                     "-g", "-f", "bestaudio",
                     "--cookies", os.path.expanduser("~/.unoq/yt_cache/cookies.txt"),
                     "--remote-components", "ejs:github",
                     url],
                    capture_output=True, text=True, timeout=15,
                )
                if result.returncode == 0 and result.stdout.strip():
                    stream_url = result.stdout.strip().split('\n')[0]
                    get_music_cache().set_stream(video_id, stream_url)
                    print(f"[music_player] Pre-cached stream URL for next track: {next_t['title']}")
        except Exception:
            pass

    def _auto_advance():
        player = _get_player()
        fail_count = 0
        while not state.is_cancelled(gen):
            # Wait for current track to finish
            while player.is_playing() and not state.is_cancelled(gen):
                # Pre-fetch next track at 80% completion
                if not _prefetched_done.is_set() and player.is_playing():
                    current = player.get_current_track()
                    if current:
                        elapsed = player.get_position_ms() / 1000
                        duration = current.get("duration_ms", 0) / 1000
                        if duration > 0 and elapsed > duration * 0.8:
                            _prefetched_done.set()
                            threading.Thread(target=_prefetch_next_track, daemon=True).start()
                time.sleep(0.5)
            if state.is_cancelled(gen):
                break
            # Wait if paused — don't advance while paused
            while state._pause_event.is_set() and not state.is_cancelled(gen):
                time.sleep(0.5)
            if state.is_cancelled(gen):
                break
            if state._pause_event.is_set():
                continue
            # If player was resumed (still playing same track), go back to wait
            if player.is_playing():
                continue
            # Get next track (serialized with user next/prev to avoid double-skip)
            with _advance_lock:
                if state.is_cancelled(gen):
                    break
                next_t = state.next_track()
                if next_t is None:
                    print(f"[music_player] Playlist '{state.playlist_name}' finished")
                    _save_playlist_context(state)
                    _set_playlist_state(None)
                    break
                if state.is_cancelled(gen):
                    break
                print(f"[music_player] Playlist next: {next_t['title']} ({state.current_index + 1}/{len(state.tracks)})")
                play_track_direct(next_t)
            if not _wait_playback_start(player):
                fail_count += 1
                if fail_count >= 3:
                    print(f"[music_player] {fail_count} consecutive tracks failed to start; "
                          f"stopping playlist '{state.playlist_name}'")
                    state.cancel()
                    _save_playlist_context(state)
                    _set_playlist_state(None)
                    break
                print(f"[music_player] Track failed to start, skipping (failure {fail_count}/3)")
                time.sleep(1.0)
                continue
            fail_count = 0

    threading.Thread(target=_auto_advance, daemon=True).start()


def playlist_next() -> bool:
    """Advance to next track in active playlist."""
    state = _get_playlist_state()
    if state is None:
        return False
    if state.is_done():
        _save_playlist_context(state)
        _set_playlist_state(None)
        return False

    state.cancel()

    with _advance_lock:
        next_t = state.next_track()
        if next_t is None:
            _save_playlist_context(state)
            _set_playlist_state(None)
            return False

        print(f"[music_player] Playlist next: {next_t['title']} ({state.current_index + 1}/{len(state.tracks)})")
        play_track_direct(next_t)

        _start_auto_advance(state)
    return True


def playlist_prev() -> bool:
    """Go to previous track in active playlist."""
    state = _get_playlist_state()
    if state is None:
        return False

    state.cancel()

    with _advance_lock:
        prev_t = state.prev_track()
        if prev_t is None:
            print("[music_player] No previous track in playlist")
            return False

        print(f"[music_player] Playlist prev: {prev_t['title']} ({state.current_index + 1}/{len(state.tracks)})")
        play_track_direct(prev_t)

        _start_auto_advance(state)
    return True


# ──────────────────────────────────────────────────────────────────────────────
# Playlist Management (CRUD + actions)
# ──────────────────────────────────────────────────────────────────────────────

def _add_song_to_playlist(mgr, playlist_name: str, song_name: str) -> str:
    try:
        from youtube_client import get_youtube_client
        search_result = get_youtube_client().search(song_name, limit=1)
        if search_result and search_result.tracks:
            track = search_result.tracks[0]
            track_data = {
                "title": track.title or song_name,
                "artist": track.artist or "",
                "video_id": track.video_id or "",
                "url": track.url or "",
                "duration": track.duration or 0,
            }
            return mgr.add_song(playlist_name, track_data)
        else:
            print(f"[music_player] Could not find '{song_name}' on YouTube")
            return "not_found"
    except Exception as e:
        print(f"[music_player] Search error: {e}")
        return "search_error"


def _handle_playlist_action(action: str, song: str, playlist_name: str, result: dict) -> str:
    from playlist_manager import get_playlist_manager
    mgr = get_playlist_manager()

    if action == "create_playlist":
        if playlist_name:
            created = mgr.create_playlist(playlist_name)
            if created:
                if song:
                    return _add_song_to_playlist(mgr, playlist_name, song)
                return "created"
            else:
                if song:
                    return _add_song_to_playlist(mgr, playlist_name, song)
                return "already_exists"
        else:
            return "no_name"

    elif action == "delete_playlist":
        if playlist_name:
            mgr.delete_playlist(playlist_name)
            return "deleted"
        else:
            return "no_name"

    elif action == "rename_playlist":
        new_name = result["slots"].get("new_playlist_name")
        if playlist_name and new_name:
            mgr.rename_playlist(playlist_name, new_name)
            return "renamed"
        else:
            return "no_name"

    elif action == "add_to_playlist":
        if not playlist_name:
            return "no_name"
        if song:
            return _add_song_to_playlist(mgr, playlist_name, song)
        try:
            current = get_current_track()
        except Exception:
            current = None
        if current:
            track_data = {
                "title": current["name"],
                "artist": current["artist"],
                "video_id": "",
                "url": current.get("uri", ""),
                "duration": current.get("duration_ms", 0) // 1000,
            }
            return mgr.add_song(playlist_name, track_data)
        else:
            return "no_song"

    elif action == "remove_from_playlist":
        if playlist_name and song:
            mgr.remove_song(playlist_name, song)
            return "removed"
        else:
            return "no_name"

    elif action == "list_playlists":
        if playlist_name:
            tracks = mgr.get_playlist(playlist_name)
            if tracks:
                lines = []
                for i, t in enumerate(tracks, 1):
                    title = t.get("title", "Unknown")
                    title = re.sub(r'\s*[\(\[][^\)\]]*[\)\]]\s*', ' ', title).strip()
                    if " - " in title:
                        lines.append(f"{i}. {title}")
                    else:
                        artist = t.get("artist", "")
                        if artist and artist != "Unknown Artist":
                            lines.append(f"{i}. {title} by {artist}")
                        else:
                            lines.append(f"{i}. {title}")
                songs_text = ". ".join(lines)
                print(f"[music_player] {playlist_name}: {songs_text}")
                return "listed_songs"
            else:
                return "empty"
        else:
            playlists = mgr.list_playlists()
            if playlists:
                lines = []
                for name, count in playlists.items():
                    lines.append(f"{name} ({count} song{'s' if count != 1 else ''})")
                print(f"[music_player] Playlists: {', '.join(lines)}")
                return "listed"
            else:
                return "empty"

    elif action == "play_playlist":
        if playlist_name:
            repeat_mode = result.get("slots", {}).get("repeat_mode")
            if play_playlist_tracks(playlist_name, repeat_mode=repeat_mode):
                return "playing"
            return "playlist_not_found"
        else:
            return "no_name"

    elif action == "play_playlist_repeat":
        if playlist_name:
            if play_playlist_tracks(playlist_name, repeat_mode="track"):
                return "playing"
            return "playlist_not_found"
        else:
            return "no_name"

    elif action == "exit_playlist":
        if exit_playlist():
            return "exited"
        else:
            return "no_playlist"

    elif action == "continue_playlist":
        if continue_playlist():
            return "playing"
        else:
            return "no_playlist"

    return "unknown"


def get_current_track() -> Optional[Dict[str, Any]]:
    player = _get_player()
    return player.get_current_track()


def is_playing() -> bool:
    player = _get_player()
    return player.is_playing()


def pre_fetch_song(query: str):
    """Start background YouTube search + audio pre-fetch for a song."""
    from youtube_client import get_youtube_client
    player = _get_player()
    future = get_youtube_client().pre_fetch(
        query,
        player._search_cache,
        player._lock,
        player.cache_size,
    )
    def _on_search_done(f):
        try:
            track = f.result()
            if track:
                get_youtube_client().pre_fetch_audio(track)
        except Exception:
            pass
    future.add_done_callback(_on_search_done)


def pause() -> None:
    state = _get_playlist_state()
    if state:
        state._pause_event.set()
    _get_player().pause()


def resume() -> None:
    state = _get_playlist_state()
    _get_player().resume()
    if state and state._pause_event.is_set():
        state.cancel()
        state._pause_event.clear()
        _start_auto_advance(state)


def stop() -> None:
    _get_player().stop()


def set_repeat(on: bool) -> None:
    if on:
        _get_player().set_repeat("track")
    else:
        _get_player().set_repeat("off")


def ensure_ready(timeout: int = 30) -> bool:
    player = _get_player()
    if hasattr(player, 'ensure_ready'):
        return player.ensure_ready(timeout)
    return True


# Backward compat
play_song = play_track
