"""
youtube_player.py — UNOQ's high-level YouTube playback backend.

Responsibilities:
- Search with simple caching (no repeated API calls for same query)
- High-level playback operations (play_song, play_next, etc.)
- Audio playback via AudioPlayback (ffmpeg decode + sounddevice output)
- Interrupt handling: pause/resume with position tracking
"""

import os
import time
import threading
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

from youtube_client import YouTubeClient, Track
from music_cache import get_music_cache
from audio_playback import AudioPlayback


@dataclass
class PlaybackContext:
    track: Track
    position_sec: float
    was_playing: bool


class YouTubePlayer:

    def __init__(
        self,
        client: YouTubeClient,
        cache_size: int = 50,
        audio_processor=None,
    ):
        self.client = client
        self.cache_size = cache_size
        self._playback = AudioPlayback(audio_processor=audio_processor)

        self._lock = threading.RLock()
        self._search_cache: dict = {}
        self._current_track: Optional[Track] = None
        self._last_track: Optional[Track] = None
        self._playback_start_time: Optional[float] = None
        self._paused_position: Optional[float] = None
        self._paused_track: Optional[Track] = None
        self._repeat_mode: str = "off"

    @staticmethod
    def _normalize_query(query: str) -> str:
        return query.lower().strip()

    def _search_track(self, query: str) -> Optional[Track]:
        normalized = self._normalize_query(query)
        cache = get_music_cache()
        cached = cache.get_search(normalized)
        if cached:
            track = Track(
                url=cached.url,
                video_id=cached.video_id,
                title=cached.title,
                artist=cached.artist,
                duration=cached.duration,
                thumbnail=cached.thumbnail,
            )
            print(f"[YouTubePlayer] Persistent cache hit: {track.title} by {track.artist}")
            return track

        enhanced_query = query + " song"
        track = self.client.wait_for_prefetch(query, timeout=0.5)
        if track:
            cache.set_search(normalized, {
                "url": track.url, "video_id": track.video_id,
                "title": track.title, "artist": track.artist,
                "duration": track.duration, "thumbnail": track.thumbnail,
            })
            print(f"[YouTubePlayer] Pre-fetch hit: {track.title} by {track.artist}")
            return track

        result = self.client.search(enhanced_query, limit=1)
        if result.tracks:
            track = result.tracks[0]
            cache.set_search(normalized, {
                "url": track.url, "video_id": track.video_id,
                "title": track.title, "artist": track.artist,
                "duration": track.duration, "thumbnail": track.thumbnail,
            })
            return track
        return None

    def _play_stream(self, video_url: str, start_sec: float = 0,
                     track: Optional[Track] = None) -> bool:
        """Start playback. video_url must be a YouTube watch URL
        (not a googlevideo CDN URL) — audio_playback runs yt-dlp internally."""
        def _on_track_finish():
            self._handle_track_finish()

        self._playback.play_stream(
            video_url, start_sec=start_sec, track=track,
            on_finish=_on_track_finish,
        )
        self._playback_start_time = time.time() - start_sec

        return True

    def _handle_track_finish(self):
        with self._lock:
            if self._repeat_mode == "track" and self._current_track:
                track = self._current_track
                print(f"[YouTubePlayer] Repeating: {track.title}")
                self._play_stream(track.url, track=track)

    def _stop_playback(self):
        self._repeat_mode = "off"
        self._playback.stop()
        self._playback_start_time = None

    def play_song(self, query: str) -> bool:
        track = self._search_track(query)
        if not track:
            print(f"[YouTubePlayer] No results for: {query}")
            return False

        with self._lock:
            self._stop_playback()
            print(f"[YouTubePlayer] Playing: {track.title} by {track.artist}")
            self._current_track = track
            self._last_track = track
            self._paused_position = None
            self._paused_track = None

        return self._play_stream(track.url, track=track)

    def play_track_direct(self, track_data: dict) -> bool:
        track = Track(
            url=track_data.get("url", ""),
            video_id=track_data.get("video_id", ""),
            title=track_data.get("title", "Unknown"),
            artist=track_data.get("artist", "Unknown"),
            duration=track_data.get("duration", 0),
            thumbnail=track_data.get("thumbnail", ""),
        )

        with self._lock:
            self._stop_playback()
            print(f"[YouTubePlayer] Playing direct: {track.title} by {track.artist}")
            self._current_track = track
            self._last_track = track
            self._paused_position = None
            self._paused_track = None

        return self._play_stream(track.url, track=track)

    def play_next(self, query: str = "", played_songs: list = None) -> bool:
        played_songs = played_songs or []
        with self._lock:
            search_query = query or (self._current_track.artist if self._current_track else "")
        print(f"[YouTubePlayer] play_next: query='{search_query}', played={played_songs}")

        if not search_query:
            print("[YouTubePlayer] No query context for next track, stopping current")
            self._stop_playback()
            return False

        result = self.client.search(search_query, limit=10)
        available = [t for t in result.tracks
                     if not any(t.title.lower() in p.lower() or p.lower() in t.title.lower()
                                for p in played_songs)]
        if not available:
            print(f"[YouTubePlayer] All {len(result.tracks)} results already played, picking from all")
            available = result.tracks
        if not available:
            print(f"[YouTubePlayer] No results for: {search_query}")
            self._stop_playback()
            return False

        track = available[0]

        self._stop_playback()
        print(f"[YouTubePlayer] Playing next: {track.title} by {track.artist}")

        with self._lock:
            self._current_track = track
            self._last_track = track
            self._paused_position = None
            self._paused_track = None

        return self._play_stream(track.url, track=track)

    def play_previous(self, played_songs: list = None) -> bool:
        played_songs = played_songs or []
        print(f"[YouTubePlayer] play_previous: played={played_songs}")

        if not played_songs:
            print("[YouTubePlayer] No previous track history")
            self._stop_playback()
            return False

        current_title = self._current_track.title if self._current_track else ""
        candidates = [p for p in played_songs if p.lower() != current_title.lower()]
        if not candidates:
            candidates = played_songs
        previous_title = candidates[-1]
        result = self.client.search(previous_title, limit=5)
        track = None
        for t in result.tracks:
            if t.title.lower() == previous_title.lower() or previous_title.lower() in t.title.lower():
                track = t
                break
        if not track and result.tracks:
            track = result.tracks[0]
        if not track:
            print(f"[YouTubePlayer] Could not find previous track: {previous_title}")
            self._stop_playback()
            return False

        self._stop_playback()
        print(f"[YouTubePlayer] Playing previous: {track.title} by {track.artist}")

        with self._lock:
            self._current_track = track
            self._last_track = track
            self._paused_position = None
            self._paused_track = None

        return self._play_stream(track.url, track=track)

    def pause(self) -> bool:
        if not self._playback.is_playing and not self._playback._paused:
            return False

        position = self._playback.position_sec
        self._playback.pause()

        with self._lock:
            self._paused_position = position
            self._paused_track = self._current_track

        print(f"[YouTubePlayer] Paused at {position:.1f}s (track={self._current_track.title if self._current_track else 'None'})")
        return True

    def resume(self) -> bool:
        with self._lock:
            if not self._paused_track or self._paused_position is None:
                track = self._current_track or self._last_track
                if not track:
                    return False
                return self._play_stream(track.url, track=track)
            track = self._paused_track
            position = self._paused_position

        print(f"[YouTubePlayer] Resuming: {track.title} from {position:.1f}s")

        if self._play_stream(track.url, start_sec=position, track=track):
            with self._lock:
                self._current_track = track
                self._paused_position = None
                self._paused_track = None
            return True
        return False

    def stop(self) -> bool:
        self._stop_playback()
        with self._lock:
            self._current_track = None
            self._paused_position = None
            self._paused_track = None
        return True

    def volume(self, percent: int) -> bool:
        print("[YouTubePlayer] Volume control not implemented")
        return True

    def set_repeat(self, mode: str) -> bool:
        with self._lock:
            self._repeat_mode = mode
        print(f"[YouTubePlayer] Repeat mode set to: {mode}")
        return True

    def set_shuffle(self, enabled: bool) -> bool:
        return True

    def get_current_track(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self._current_track:
                return None
            track = self._current_track
            progress = 0
            if self._playback.is_playing:
                progress = int(self._playback.position_sec * 1000)
            elif self._paused_position is not None:
                progress = int(self._paused_position * 1000)
            return {
                "name": track.title,
                "artist": track.artist,
                "album": "",
                "duration_ms": track.duration * 1000,
                "progress_ms": progress,
                "is_playing": self._playback.is_playing,
                "uri": track.url,
            }

    def is_playing(self) -> bool:
        return self._playback.is_playing

    def get_position_ms(self) -> int:
        return int(self._playback.position_sec * 1000)

    def ensure_ready(self, timeout: int = 30) -> bool:
        return True

    def close(self):
        self.stop()
        self.client.close()
