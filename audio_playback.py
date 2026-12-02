"""
audio_playback.py — Python-based audio player replacing ffplay.

Decodes audio via ffmpeg subprocess (to raw PCM) and plays through
sounddevice at the NATIVE sample rate / channels for full quality.
Provides a downsampled 16kHz mono reference to the AudioProcessor for AEC.

Fallback: if AudioProcessor is unavailable, plays without AEC reference.
"""

import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
import numpy as np
import soundfile as sf

from audio_processing import AudioProcessor, SAMPLE_RATE
from audio_aec import WEBRTC_FRAME_SIZE
import board_audio
import board_output

# Ensure venv tools (yt-dlp) are on PATH even under systemd / adb shells.
_venv_bin = str(Path(sys.prefix) / "bin")
if _venv_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _venv_bin + os.pathsep + os.environ.get("PATH", "")

# Size of each read from ffmpeg stdout. 4096 bytes (~20ms at 48kHz stereo)
# keeps reads fast and avoids blocking on macOS pipe buffer (64KB).
_READ_CHUNK = 4096

# Single source of yt-dlp cookies for all YouTube stream extraction.
COOKIES_FILE = os.path.expanduser("~/.unoq/yt_cache/cookies.txt")



_PREBUF_DIR = "/tmp"
_PREBUF_MIN_SIZE = 50000  # 50KB minimum for a valid pre-buffer


def _extract_video_id(url: str) -> str | None:
    """Extract YouTube video ID from a watch URL."""
    m = re.search(r"(?:v=|/)([a-zA-Z0-9_-]{11})", url)
    return m.group(1) if m else None


def _downsample_for_aec(pcm: np.ndarray, src_rate: int, src_channels: int) -> np.ndarray:
    """Downsample PCM to 16kHz mono for AEC reference.
    Uses linear interpolation (stateless, no boundary artifacts per chunk)
    and round() to eliminate the ~22 samples/sec drift from int() truncation."""
    if src_channels > 1:
        pcm = pcm.reshape(-1, src_channels).mean(axis=1).astype(np.float32)

    if src_rate == SAMPLE_RATE:
        return pcm.astype(np.int16)

    ratio = src_rate / SAMPLE_RATE
    num_samples = int(round(len(pcm) / ratio))
    if num_samples == 0:
        return np.array([], dtype=np.int16)
    src_indices = np.arange(num_samples) * ratio
    downsampled = np.interp(src_indices, np.arange(len(pcm)), pcm.astype(np.float64))
    return np.clip(downsampled, -32768, 32767).astype(np.int16)


class AudioPlayback:

    def __init__(self, audio_processor: AudioProcessor | None = None):
        self._processor = audio_processor
        self._lock = threading.RLock()
        self._ffmpeg_proc: subprocess.Popen | None = None
        self._ytdlp_proc: subprocess.Popen | None = None
        self._child_pids: set[int] = set()
        self._sd_stream: object | None = None
        self._playback_thread: threading.Thread | None = None
        self._playing = False
        self._paused = False
        self._play_gen = 0
        self._stop_event = threading.Event()
        self._pause_silence_event = threading.Event()
        self._silence_thread: threading.Thread | None = None
        self._position_sec = 0.0
        self._start_time = 0.0
        self._current_url = ""
        self._current_track = None
        self._on_finish = None
        self._blocksize = 480

        self._play_rate = board_output.playback_rate(44100)
        self._play_channels = 2

        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self._first_audio_event = threading.Event()
        self._silence_ref_thread: threading.Thread | None = None

    @property
    def is_playing(self) -> bool:
        return self._playing and not self._paused

    @property
    def position_sec(self) -> float:
        with self._lock:
            if self._paused:
                return self._position_sec
            if self._playing and self._start_time > 0:
                return time.time() - self._start_time
            return self._position_sec

    def play_stream(self, url: str, start_sec: float = 0, track=None,
                    on_finish=None) -> bool:
        with self._lock:
            if self._playing:
                self._do_stop()
            self._current_url = url
            self._current_track = track
            self._on_finish = on_finish
            self._position_sec = start_sec
            self._play_gen += 1
            self._stop_event.clear()
            self._playing = True
            self._paused = False
            self._first_audio_event.clear()
            old_thread = self._playback_thread

        if old_thread is not None and old_thread.is_alive() and old_thread is not threading.current_thread():
            old_thread.join(timeout=3.0)

        self._playback_thread = threading.Thread(
            target=self._play_loop, args=(url, start_sec), daemon=True
        )
        self._playback_thread.start()
        return True

    def _play_loop(self, url: str, start_sec: float):
        my_gen = self._play_gen
        on_finish = self._on_finish
        max_retries = 3
        for attempt in range(max_retries):
            self._stderr_lines.clear()
            premat = self._run_ffmpeg_play(url, start_sec, my_gen)

            if premat is None:
                break

            if premat and not self._stop_event.is_set() and attempt < max_retries - 1:
                elapsed = self.position_sec
                print(f"[AudioPlayback] Premature EOF at {elapsed:.1f}s, "
                      f"retrying (attempt {attempt + 2}/{max_retries})")
                # Invalidate cached stream URL (might be expired/403)
                vid = _extract_video_id(url)
                if vid:
                    from music_cache import get_music_cache
                    get_music_cache().invalidate_stream(vid)
                start_sec = elapsed
                time.sleep(0.5)
                continue
            else:
                break

        with self._lock:
            if self._play_gen == my_gen:
                self._playing = False
                self._paused = False
        if on_finish and not self._stop_event.is_set() and self._play_gen == my_gen:
            try:
                on_finish()
            except Exception:
                pass

    def _run_ffmpeg_play(self, url: str, start_sec: float, my_gen: int) -> bool | None:
        """Play audio via ffmpeg pipeline.
        Returns True if premature EOF, False if normal completion, None on error.
        The caller uses this to decide whether to retry."""
        self._play_rate = board_output.playback_rate(44100)
        self._play_channels = 2

        if self._stop_event.is_set():
            return None

        video_id = _extract_video_id(url)
        ffmpeg_cmd = None

        # PATH 1: Cached stream URL (fastest — skip yt-dlp entirely)
        if video_id:
            from music_cache import get_music_cache
            stream_url = get_music_cache().get_stream(video_id)
            if stream_url:
                print(f"[AudioPlayback] Using cached stream URL ({len(stream_url)} chars)")
                ffmpeg_cmd = [
                    "ffmpeg",
                    "-loglevel", "error",
                    "-nostats",
                    "-fflags", "nobuffer",
                    "-flags", "low_delay",
                    "-ss", str(start_sec),
                    "-i", stream_url,
                    "-f", "s16le",
                    "-acodec", "pcm_s16le",
                    "-ar", str(self._play_rate),
                    "-ac", "2",
                    "pipe:1",
                ]

        # PATH 2: Pre-buffered audio file
        # NOTE: Do NOT delete before ffmpeg opens — TOCTOU race. Let ffmpeg read
        # it directly; pre_fetch_audio will overwrite with fresh data next time.
        if ffmpeg_cmd is None and video_id:
            prebuf_path = os.path.join(_PREBUF_DIR, f"unok_prebuf_{video_id}.webm")
            if (os.path.exists(prebuf_path) and os.path.getsize(prebuf_path) > _PREBUF_MIN_SIZE
                    and not os.path.exists(prebuf_path + ".part")):
                print(f"[AudioPlayback] Using pre-buffered audio ({os.path.getsize(prebuf_path)} bytes)")
                ffmpeg_cmd = [
                    "ffmpeg",
                    "-loglevel", "error",
                    "-nostats",
                    "-fflags", "nobuffer",
                    "-flags", "low_delay",
                    "-ss", str(start_sec),
                    "-i", prebuf_path,
                    "-f", "s16le",
                    "-acodec", "pcm_s16le",
                    "-ar", str(self._play_rate),
                    "-ac", "2",
                    "pipe:1",
                ]

        # PATH 3: yt-dlp pipe (default — also cache stream URL in background)
        if ffmpeg_cmd is None:
            # Cache the stream URL in background so next play is instant
            if video_id:
                threading.Thread(
                    target=self._cache_stream_url, args=(url, video_id),
                    daemon=True,
                ).start()

            ytdlp_cmd = [
                "yt-dlp",
                "--no-warnings",
                "--no-check-certificates",
                "-f", "bestaudio",
                "--cookies", COOKIES_FILE,
                "-o", "-",
                url,
            ]
            ffmpeg_cmd = [
                "ffmpeg",
                "-loglevel", "error",
                "-nostats",
                "-fflags", "nobuffer",
                "-flags", "low_delay",
                "-i", "pipe:0",
                "-ss", str(start_sec),
                "-f", "s16le",
                "-acodec", "pcm_s16le",
                "-ar", str(self._play_rate),
                "-ac", "2",
                "pipe:1",
            ]
            try:
                self._ytdlp_proc = subprocess.Popen(
                    ytdlp_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                self._child_pids.add(self._ytdlp_proc.pid)
                self._ffmpeg_proc = subprocess.Popen(
                    ffmpeg_cmd,
                    stdin=self._ytdlp_proc.stdout,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                self._child_pids.add(self._ffmpeg_proc.pid)
                self._ytdlp_proc.stdout.close()
            except Exception as e:
                print(f"[AudioPlayback] Pipeline start error: {e}")
                self._cleanup_output(my_gen)
                return None
        else:
            # Stream URL or pre-buffer: start ffmpeg directly (no yt-dlp)
            try:
                self._ffmpeg_proc = subprocess.Popen(
                    ffmpeg_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                self._child_pids.add(self._ffmpeg_proc.pid)
            except Exception as e:
                print(f"[AudioPlayback] ffmpeg error: {e}")
                self._cleanup_output(my_gen)
                return None

        # Push silence ref to AEC while ffmpeg starts up
        self._first_audio_event.clear()
        if self._processor:
            self._silence_ref_thread = threading.Thread(
                target=self._push_silence_ref_loop, daemon=True
            )
            self._silence_ref_thread.start()

        def _drain_stderr():
            try:
                while self._ffmpeg_proc and self._ffmpeg_proc.stderr:
                    line = self._ffmpeg_proc.stderr.readline()
                    if not line:
                        break
                    self._stderr_lines.append(line.decode("utf-8", errors="replace").strip())
            except Exception:
                pass

        self._stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        self._stderr_thread.start()

        self._start_time = time.time() - start_sec

        try:
            self._sd_stream = board_output.get_output_stream(
                self._play_rate, self._play_channels, self._blocksize,
            )
            self._sd_stream.start()
        except Exception as e:
            print(f"[AudioPlayback] sounddevice error: {e}")
            self._cleanup_output(my_gen)
            return None

        bytes_per_frame = self._play_channels * 2
        total_bytes_read = 0
        total_frames = 0
        ref_pos = 0
        try:
            proc = self._ffmpeg_proc
            while not self._stop_event.is_set() and proc is not None:
                data = proc.stdout.read(_READ_CHUNK)
                if not data:
                    break
                remainder = len(data) % bytes_per_frame
                if remainder:
                    data = data[:len(data) - remainder]
                if not data:
                    continue
                pcm = np.frombuffer(data, dtype=np.int16)
                if not self._first_audio_event.is_set():
                    self._first_audio_event.set()

                frames_chunk = len(pcm) // self._play_channels
                total_frames += frames_chunk

                if self._processor and len(pcm) > 0:
                    ref_target = total_frames * SAMPLE_RATE // self._play_rate
                    if ref_target > ref_pos:
                        ref_full = _downsample_for_aec(pcm, self._play_rate, self._play_channels)
                        ref_needed = ref_target - ref_pos
                        if ref_needed > 0 and len(ref_full) > 0:
                            ref = ref_full[:min(ref_needed, len(ref_full))]
                            self._processor.push_reference(ref)
                    ref_pos = ref_target

                with self._lock:
                    out = self._sd_stream
                    if (out is not None and not self._stop_event.is_set()
                            and self._play_gen == my_gen):
                        out.write(pcm)
                total_bytes_read += len(data)
        except Exception as e:
            if not self._stop_event.is_set():
                print(f"[AudioPlayback] Read error: {e}")
        finally:
            self._cleanup_output(my_gen)

        if self._stop_event.is_set():
            return None

        elapsed = time.time() - self._start_time
        duration = getattr(self._current_track, 'duration', 0) if self._current_track else 0
        if duration and elapsed < duration * 0.5:
            if self._stderr_lines:
                print(f"[AudioPlayback] pipeline stderr: {'; '.join(self._stderr_lines[:5])}")
            return True

        return False

    def _push_silence_ref_loop(self):
        """Push silence frames to AEC ref buffer until real audio arrives."""
        silence_chunk = np.zeros(WEBRTC_FRAME_SIZE, dtype=np.int16)
        while not self._first_audio_event.is_set() and not self._stop_event.is_set():
            self._processor.push_reference(silence_chunk)
            time.sleep(0.01)  # 10ms intervals = 16 samples at 16kHz

    def _cache_stream_url(self, url: str, video_id: str):
        """Background: extract stream URL via yt-dlp -g and cache for next play."""
        from music_cache import get_music_cache
        try:
            result = subprocess.run(
                ["yt-dlp", "--no-warnings", "--no-check-certificates",
                 "-g", "-f", "bestaudio",
                 "--cookies", COOKIES_FILE,
                 url],
                capture_output=True, text=True, timeout=15,
            )
            if result.returncode == 0 and result.stdout.strip():
                stream_url = result.stdout.strip().split('\n')[0]
                get_music_cache().set_stream(video_id, stream_url)
                print(f"[AudioPlayback] Cached stream URL for {video_id}")
        except Exception:
            pass

    def _cleanup_output(self, my_gen: int | None = None):
        with self._lock:
            if my_gen is not None and self._play_gen != my_gen:
                return
            try:
                if self._sd_stream:
                    try:
                        self._sd_stream.stop()
                    except Exception:
                        pass
                    time.sleep(0.15)
                    try:
                        self._sd_stream.close()
                    except Exception:
                        pass
                    self._sd_stream = None
            except Exception:
                self._sd_stream = None
            self._kill_subprocesses()

    def _kill_subprocesses(self):
        """Kill ffmpeg and yt-dlp subprocesses without touching sd_stream."""
        for pid in list(self._child_pids):
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            self._child_pids.discard(pid)
        try:
            if self._ytdlp_proc:
                try:
                    if self._ytdlp_proc.stdout:
                        self._ytdlp_proc.stdout.close()
                except Exception:
                    pass
                try:
                    if self._ytdlp_proc.stderr:
                        self._ytdlp_proc.stderr.close()
                except Exception:
                    pass
                try:
                    self._ytdlp_proc.kill()
                except Exception:
                    pass
                try:
                    self._ytdlp_proc.wait(timeout=0.5)
                except Exception:
                    pass
                self._ytdlp_proc = None
        except Exception:
            self._ytdlp_proc = None
        try:
            if self._ffmpeg_proc:
                try:
                    if self._ffmpeg_proc.stdout:
                        self._ffmpeg_proc.stdout.close()
                except Exception:
                    pass
                try:
                    if self._ffmpeg_proc.stderr:
                        self._ffmpeg_proc.stderr.close()
                except Exception:
                    pass
                try:
                    self._ffmpeg_proc.kill()
                except Exception:
                    pass
                try:
                    self._ffmpeg_proc.wait(timeout=0.5)
                except Exception:
                    pass
                self._ffmpeg_proc = None
        except Exception:
            self._ffmpeg_proc = None

    def _play_silence_loop(self):
        """Write silence to sd_stream while paused — keeps CoreAudio/AEC alive."""
        silence = np.zeros(self._blocksize * self._play_channels, dtype=np.int16)
        while not self._pause_silence_event.is_set():
            try:
                with self._lock:
                    out = self._sd_stream
                    if out is not None and not self._stop_event.is_set():
                        out.write(silence)
                if self._processor:
                    ref = _downsample_for_aec(silence, self._play_rate, self._play_channels)
                    if len(ref) > 0:
                        self._processor.push_reference(ref)
            except Exception:
                break
            time.sleep(0.01)

    def _do_stop(self):
        self._stop_event.set()
        self._pause_silence_event.set()
        self._position_sec = 0.0
        self._playing = False
        self._paused = False
        sil = self._silence_thread
        self._silence_thread = None
        if sil is not None and sil.is_alive():
            sil.join(timeout=1.0)
        self._cleanup_output()

    def pause(self) -> bool:
        with self._lock:
            if not self._playing or self._paused:
                return False
            self._position_sec = self.position_sec
            self._paused = True
            # Clear silence event BEFORE stop_event — prevents old thread's
            # _cleanup_output from setting it before silence loop starts.
            self._pause_silence_event.clear()
            # Start silence thread while sd_stream is still alive
            if self._sd_stream is not None:
                self._silence_thread = threading.Thread(
                    target=self._play_silence_loop, daemon=True,
                )
                self._silence_thread.start()
            self._stop_event.set()
        # Kill ffmpeg/ytdlp subprocesses (they're no longer needed)
        self._kill_subprocesses()
        print(f"[AudioPlayback] Paused at {self._position_sec:.1f}s")
        return True

    def resume(self) -> bool:
        with self._lock:
            if not self._paused or not self._current_url:
                return False
            pos = self._position_sec
            url = self._current_url
            self._pause_silence_event.set()
            sil_thread = self._silence_thread
            self._silence_thread = None
            old_thread = self._playback_thread
            self._play_gen += 1
            self._stop_event.clear()
            self._paused = False
            self._playing = True

        if sil_thread is not None and sil_thread.is_alive():
            sil_thread.join()

        # Close old silence-occupied stream — new one will be created in _play_loop
        self._cleanup_output()

        if old_thread is not None and old_thread.is_alive():
            old_thread.join(timeout=3.0)

        self._playback_thread = threading.Thread(
            target=self._play_loop, args=(url, pos), daemon=True
        )
        self._playback_thread.start()
        print(f"[AudioPlayback] Resuming from {pos:.1f}s")
        return True

    def stop(self):
        with self._lock:
            self._current_url = ""
            self._current_track = None
            self._on_finish = None
            self._pause_silence_event.set()
            self._do_stop()
            self._playing = False
        print("[AudioPlayback] Stopped")

    def play_file(self, file_path: str) -> bool:
        if not os.path.exists(file_path):
            print(f"[AudioPlayback] File not found: {file_path}")
            return False

        with self._lock:
            if self._playing:
                self._do_stop()
            self._current_url = ""
            self._play_gen += 1
            self._playing = True
            self._paused = False
            self._stop_event.clear()
            old_thread = self._playback_thread

        if old_thread is not None and old_thread.is_alive():
            old_thread.join(timeout=3.0)

        self._playback_thread = threading.Thread(
            target=self._play_file_loop, args=(file_path,), daemon=True
        )
        self._playback_thread.start()
        return True

    def _play_file_loop(self, file_path: str):
        my_gen = self._play_gen
        try:
            audio, sr = sf.read(file_path, dtype="int16", always_2d=False)
            if audio.ndim > 1:
                channels = audio.shape[1]
                audio_for_ref = _downsample_for_aec(audio, sr, channels)
                audio_for_speaker = audio
            else:
                channels = 1
                audio_for_ref = _downsample_for_aec(audio, sr, 1)
                audio_for_speaker = audio

            self._play_rate = board_output.playback_rate(sr)
            self._play_channels = channels

            if self._play_rate != sr:
                audio_for_speaker = board_audio.resample_pcm(
                    audio_for_speaker, sr, self._play_rate)

            self._sd_stream = board_output.get_output_stream(
                self._play_rate, channels, self._blocksize,
            )
            self._sd_stream.start()

            self._start_time = time.time()
            chunk_size = self._blocksize * channels
            # Reference position tracks ORIGINAL sample space; audio_for_speaker
            # may have been resampled to the device rate, so map indices back.
            ref_pos = 0
            ref_step_num = SAMPLE_RATE
            ref_step_den = self._play_rate

            for i in range(0, len(audio_for_speaker), chunk_size):
                if self._stop_event.is_set():
                    break
                chunk = audio_for_speaker[i:i + chunk_size]

                ref_target = (i + chunk_size) * ref_step_num // ref_step_den
                if ref_target > ref_pos and ref_target <= len(audio_for_ref):
                    ref_chunk = audio_for_ref[ref_pos:ref_target]
                    if self._processor and len(ref_chunk) > 0:
                        self._processor.push_reference(ref_chunk)
                    ref_pos = ref_target

                with self._lock:
                    out = self._sd_stream
                    if (out is not None and not self._stop_event.is_set()
                            and self._play_gen == my_gen):
                        out.write(chunk)

        except Exception as e:
            if not self._stop_event.is_set():
                print(f"[AudioPlayback] File play error: {e}")
        finally:
            self._cleanup_output(my_gen)
            with self._lock:
                if self._play_gen == my_gen:
                    self._playing = False


