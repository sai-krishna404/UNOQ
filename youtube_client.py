"""
youtube_client.py — Fast YouTube search and stream URL extraction.

Search: Innertube API via curl_cffi (~0.5-0.7s)
Stream URL: yt-dlp subprocess (~1-2s, only working method)
Total fresh play: ~2-3s (search is fast, stream is yt-dlp limited)

Features:
- curl_cffi with Chrome TLS fingerprint for fast search
- yt-dlp for stream URL extraction (the only method that works with ffplay)
- Stream URL caching via persistent music cache
- Future-based pre-fetch to overlap search with API delay
"""

import os
import re
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Optional, List, Dict
from pathlib import Path
from music_cache import get_music_cache

from curl_cffi import requests as cffi_requests

# Ensure venv tools (yt-dlp) are on PATH even under systemd / adb shells.
_venv_bin = str(Path(sys.prefix) / "bin")
if _venv_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _venv_bin + os.pathsep + os.environ.get("PATH", "")


@dataclass
class Track:
    url: str
    video_id: str
    title: str
    artist: str
    duration: int
    thumbnail: Optional[str] = None
    stream_url: Optional[str] = None
    stream_url_expires: float = 0


@dataclass
class SearchResult:
    tracks: List[Track]
    query: str


class YouTubeClient:
    INNERTUBE_API_KEY = "AIzaSyAO_FJ2SlqU8Q4STEHLGCilw_Y9_11qcW8"
    SEARCH_URL = "https://www.youtube.com/youtubei/v1/search"

    YTDLP_OPTS_BASE = [
        '--no-warnings',
        '--no-check-certificates',
        '--socket-timeout', '10',
        '--retries', '0',
        '--no-download',
        '-g',
        '--format', 'bestaudio/best',
    ]

    def __init__(self, cache_dir: str = "~/.unoq/yt_cache"):
        self.cache_dir = Path(cache_dir).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cookies_file = self.cache_dir / "cookies.txt"

        self._lock = threading.Lock()
        self._session = None
        self._prefetch_futures: Dict[str, Future] = {}
        self._music_cache = get_music_cache()

    def _get_session(self):
        with self._lock:
            if self._session is None:
                self._session = cffi_requests.Session(impersonate='chrome')
            return self._session

    # ──────────────────────────────────────────────────────────────────────────
    # Search (Innertube API via curl_cffi)
    # ──────────────────────────────────────────────────────────────────────────

    def search(self, query: str, limit: int = 1) -> SearchResult:
        payload = {
            'context': {
                'client': {
                    'clientName': 'WEB',
                    'clientVersion': '2.20240101.00.00',
                    'hl': 'en',
                    'gl': 'US',
                }
            },
            'query': query,
            'params': 'EgIQAQ%3D%3D',
        }

        session = self._get_session()
        try:
            t0 = time.time()
            response = session.post(
                self.SEARCH_URL,
                json=payload,
                params={'key': self.INNERTUBE_API_KEY},
                timeout=5,
            )
            search_time = time.time() - t0

            if response.status_code != 200:
                print(f"[YouTubeClient] Search HTTP {response.status_code}")
                return SearchResult(tracks=[], query=query)

            data = response.json()
            tracks = []
            contents = (data.get('contents', {})
                       .get('twoColumnSearchResultsRenderer', {})
                       .get('primaryContents', {})
                       .get('sectionListRenderer', {})
                       .get('contents', []))

            for section in contents:
                items = section.get('itemSectionRenderer', {}).get('contents', [])
                for item in items:
                    if 'videoRenderer' not in item:
                        continue
                    track = self._parse_video_renderer(item['videoRenderer'])
                    if track:
                        tracks.append(track)
                        if len(tracks) >= limit:
                            break
                if len(tracks) >= limit:
                    break

            if tracks:
                first = tracks[0]
                print(f"[YouTubeClient] Search: {search_time:.2f}s -> {first.title} by {first.artist}")

            return SearchResult(tracks=tracks, query=query)

        except Exception as e:
            print(f"[YouTubeClient] Search error: {e}")
            return SearchResult(tracks=[], query=query)

    def _parse_video_renderer(self, vr: dict) -> Optional[Track]:
        try:
            video_id = vr.get('videoId')
            if not video_id:
                return None

            title_runs = vr.get('title', {}).get('runs', [])
            title = title_runs[0].get('text', 'Unknown Title') if title_runs else 'Unknown Title'

            artist = 'Unknown Artist'
            owner = vr.get('ownerText', {})
            if owner and 'runs' in owner:
                artist = owner['runs'][0].get('text', 'Unknown Artist')
            elif 'longBylineText' in vr:
                byline = vr['longBylineText'].get('runs', [])
                if byline:
                    artist = byline[0].get('text', 'Unknown Artist')

            duration = 0
            if 'lengthText' in vr:
                dur_text = vr['lengthText'].get('simpleText', '') or vr['lengthText'].get('runs', [{}])[0].get('text', '')
                try:
                    parts = dur_text.split(':')
                    if len(parts) == 2:
                        duration = int(parts[0]) * 60 + int(parts[1])
                    elif len(parts) == 3:
                        duration = int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
                except (ValueError, IndexError):
                    duration = 0  # Keep track, just set duration to 0

            thumbnail = None
            thumbnails = vr.get('thumbnail', {}).get('thumbnails', [])
            if thumbnails:
                thumbnail = thumbnails[-1].get('url')

            return Track(
                url=f"https://www.youtube.com/watch?v={video_id}",
                video_id=video_id,
                title=title,
                artist=artist,
                duration=duration,
                thumbnail=thumbnail,
            )
        except Exception:
            return None

    # ──────────────────────────────────────────────────────────────────────────
    # Stream URL (yt-dlp — the only method that works with ffplay)
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def cookies_file(self) -> str:
        """Path to the Netscape cookies file for ffmpeg."""
        return str(self._cookies_file)

    # Minimum cookies required for YouTube stream URL authentication
    _YOUTUBE_COOKIES = {
        'SID', 'SSID', 'HSID', 'APISID', 'SAPISID',
        '__Secure-1PSID', '__Secure-1PAPISID', '__Secure-1PSIDTS',
        'LOGIN_INFO', 'SIDCC', 'VISITOR_INFO1_LIVE',
    }

    def get_cookies_header(self) -> Optional[str]:
        """Parse Netscape cookies file into HTTP Cookie header string.
        Only includes YouTube/Google auth cookies needed for stream URLs."""
        if not self._cookies_file.exists():
            return None
        try:
            cookies = []
            for line in self._cookies_file.read_text().splitlines():
                if line.startswith('#') or not line.strip():
                    continue
                parts = line.split('\t')
                if len(parts) >= 7:
                    domain, _, _, _, _, name, value = parts[:7]
                    if ('youtube' in domain or 'google' in domain) and name in self._YOUTUBE_COOKIES:
                        cookies.append(f"{name}={value}")
            if cookies:
                return '; '.join(cookies)
        except Exception:
            pass
        return None

    def get_stream_url(self, track: Track) -> Optional[str]:
        # Check persistent cache first
        cached_url = self._music_cache.get_stream(track.video_id)
        if cached_url:
            print(f"[YouTubeClient] Using persistent cached stream URL for {track.video_id}")
            return cached_url

        try:
            t0 = time.time()
            ytdlp_opts = list(self.YTDLP_OPTS_BASE) + [
                '--cookies', str(self._cookies_file),
            ]
            cmd = ['yt-dlp'] + ytdlp_opts + [track.url]
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=15,
            )
            extract_time = time.time() - t0

            if result.returncode == 0 and result.stdout.strip():
                stream_url = result.stdout.strip().split('\n')[0]

                # Save to persistent cache
                self._music_cache.set_stream(track.video_id, stream_url)

                print(f"[YouTubeClient] Stream URL: {extract_time:.2f}s (yt-dlp)")
                return stream_url
            else:
                print(f"[YouTubeClient] yt-dlp failed: {result.stderr[:100]}")
                return None

        except subprocess.TimeoutExpired:
            print(f"[YouTubeClient] yt-dlp timed out")
            return None
        except Exception as e:
            print(f"[YouTubeClient] Stream extraction error: {e}")
            return None

    def invalidate_stream(self, video_id: str):
        """Remove a cached stream URL (e.g. on 403 error)."""
        self._music_cache.invalidate_stream(video_id)

    def get_stream_url_by_video_id(self, video_id: str) -> Optional[str]:
        track = Track(
            url=f"https://www.youtube.com/watch?v={video_id}",
            video_id=video_id, title="", artist="", duration=0,
        )
        return self.get_stream_url(track)

    # ──────────────────────────────────────────────────────────────────────────
    # Pre-fetch (search in background, overlaps with API delay)
    # ──────────────────────────────────────────────────────────────────────────

    def pre_fetch(self, query: str, search_cache: dict, lock: threading.Lock, cache_size: int = 50):
        normalized = query.lower().strip()

        with self._lock:
            if normalized in self._prefetch_futures:
                return self._prefetch_futures[normalized]
            future = Future()
            self._prefetch_futures[normalized] = future

        def _do():
            try:
                result = self.search(query, limit=1)
                if result.tracks:
                    track = result.tracks[0]
                    with lock:
                        if len(search_cache) >= cache_size:
                            oldest = next(iter(search_cache))
                            del search_cache[oldest]
                        search_cache[normalized] = track
                    future.set_result(track)
                else:
                    future.set_result(None)
            except Exception as e:
                future.set_exception(e)
            finally:
                with self._lock:
                    self._prefetch_futures.pop(normalized, None)

        t = threading.Thread(target=_do, daemon=True)
        t.start()
        return future

    def pre_fetch_audio(self, track: Track):
        """Start background yt-dlp download of audio to pre-buffer file."""
        out_path = f"/tmp/unok_prebuf_{track.video_id}.webm"
        part_path = out_path + ".part"

        def _download():
            try:
                try:
                    os.unlink(part_path)
                except OSError:
                    pass
                cmd = [
                    "yt-dlp",
                    "--no-warnings", "--no-check-certificates",
                    "-f", "bestaudio",
                    "--cookies", str(self._cookies_file),
                    "-o", part_path,
                    track.url,
                ]
                result = subprocess.run(cmd, capture_output=True, timeout=30)
                if result.returncode == 0 and os.path.exists(part_path):
                    os.replace(part_path, out_path)
            except Exception:
                try:
                    os.unlink(part_path)
                except OSError:
                    pass

        threading.Thread(target=_download, daemon=True).start()

    def wait_for_prefetch(self, query: str, timeout: float = 3.0) -> Optional[Track]:
        normalized = query.lower().strip()
        with self._lock:
            future = self._prefetch_futures.get(normalized)
        if future:
            try:
                return future.result(timeout=timeout)
            except Exception as e:
                print(f"[youtube_client] Prefetch wait error: {e}")
                return None
        return None

    # ──────────────────────────────────────────────────────────────────────────
    # Cleanup
    # ──────────────────────────────────────────────────────────────────────────

    def close(self):
        with self._lock:
            for future in self._prefetch_futures.values():
                future.cancel()
            self._prefetch_futures.clear()
            if self._session:
                self._session.close()
                self._session = None


_youtube_client: Optional[YouTubeClient] = None
_client_lock = threading.Lock()


def get_youtube_client() -> YouTubeClient:
    global _youtube_client
    with _client_lock:
        if _youtube_client is None:
            _youtube_client = YouTubeClient()
        return _youtube_client