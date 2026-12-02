"""
speech.py — STT with wakeword-triggered recording.

Recording is handled by WakeWordDetector (continuous mic stream).
This module provides transcription via Metal/QNN/CPU whisper backends.
"""

import os
import sys
import time
import tempfile
import threading
import platform
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from stt_backends import (
    STTBackend, MetalBackend, QNNBackend, VulkanBackend, SherpaBackend, CPUBackend,
    STTResult, create_backend, create_streaming_transcriber,
    StreamingTranscriber,
)

MODEL_DIR = Path(__file__).parent / "whisper.cpp" / "models"
WHISPER_CLI = Path(__file__).parent / "whisper.cpp" / "build" / "bin" / "whisper-cli"
WHISPER_CLI_VK = Path(__file__).parent / "whisper.cpp" / "build-vk" / "bin" / "whisper-cli"

MODEL_PRIMARY = MODEL_DIR / "ggml-large-v3-turbo.bin"
MODEL_FAST = MODEL_DIR / "ggml-distil-large-v3.bin"
MODEL_UNOQ = MODEL_DIR / os.environ.get("UNOQ_STT_MODEL", "ggml-large-v3-turbo-q5_0.bin")

VAD_MODEL = MODEL_DIR / "ggml-silero-v5.1.2.bin"
VAD_MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-silero-v5.1.2.bin"

SAMPLE_RATE = 16000
FRAME_SIZE = 480
CHANNELS = 1
DTYPE = "int16"

CHUNK_DURATION_MS = 1000
PREVIEW_DURATION_MS = 800
MAX_BUFFER_SEC = 10

BEAM_SIZE = 1
BEST_OF = 1
TEMPERATURE = 0.0
MAX_CONTEXT = 16

VAD_THRESHOLD = 0.5
VAD_MIN_SPEECH_MS = 250
VAD_MIN_SILENCE_MS = 100
VAD_SPEECH_PAD_MS = 30


def _detect_platform() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "darwin":
        return "mac"
    elif system == "linux":
        try:
            for f in ("model", "compatible"):
                try:
                    with open(f"/proc/device-tree/{f}", "r") as fh:
                        text = fh.read().lower()
                except Exception:
                    continue
                if any(k in text for k in ("qrb2210", "qcm2290", "imola", "unoq", "arduino,uno")):
                    return "unoq"
        except Exception as e:
            print(f"[STT] Platform detection error: {e}")
        return "linux"
    return "unknown"


def _select_model(platform_name: str) -> Path:
    if platform_name == "unoq":
        if MODEL_UNOQ.exists():
            return MODEL_UNOQ
        if MODEL_FAST.exists():
            return MODEL_FAST
    return MODEL_PRIMARY


def _select_backend(platform_name: str) -> STTBackend:
    model_path = _select_model(platform_name)
    if platform_name == "mac":
        return MetalBackend(
            whisper_cli=str(WHISPER_CLI),
            model_path=str(model_path),
            vad_model_path=str(VAD_MODEL) if VAD_MODEL.exists() else None,
        )
    elif platform_name == "unoq":
        # GPU (Vulkan/Turnip) hangs on this board; fast CPU sherpa-onnx wins.
        return SherpaBackend()
    else:
        return CPUBackend(
            whisper_cli=str(WHISPER_CLI),
            model_path=str(model_path),
            vad_model_path=str(VAD_MODEL) if VAD_MODEL.exists() else None,
        )


class OptimizedSTT:

    def __init__(
        self,
        backend: Optional[STTBackend] = None,
        sample_rate: int = SAMPLE_RATE,
        frame_size: int = FRAME_SIZE,
        wake_detector=None,
        beam_size: int = BEAM_SIZE,
        best_of: int = BEST_OF,
        temperature: float = TEMPERATURE,
        max_context: int = MAX_CONTEXT,
        chunk_duration_ms: int = CHUNK_DURATION_MS,
        preview_duration_ms: int = PREVIEW_DURATION_MS,
        vad_threshold: float = VAD_THRESHOLD,
    ):
        self.platform = _detect_platform()
        self.backend = backend or _select_backend(self.platform)
        self.sample_rate = sample_rate
        self._wake_detector = wake_detector

        self.beam_size = beam_size
        self.best_of = best_of
        self.temperature = temperature
        self.max_context = max_context
        self.chunk_duration_ms = chunk_duration_ms
        self.preview_duration_ms = preview_duration_ms

        self._last_preview_text = ""
        self._last_preview_len = 0
        self._last_preview_time = 0.0
        self._preview_lock = threading.Lock()
        self._preview_thread: Optional[threading.Thread] = None
        self._stop_preview = threading.Event()
        self._stream_result = ""
        self._final_audio: Optional[np.ndarray] = None

        print(f"[STT] Platform: {self.platform}")
        print(f"[STT] Backend: {self.backend.name}")
        print(f"[STT] Model: {self.backend.model_path}")
        print(f"[STT] Quality: beam={beam_size}, best_of={best_of}")

    @property
    def enabled(self) -> bool:
        return self._wake_detector is not None

    @property
    def _supports_incremental(self) -> bool:
        """True when the backend can decode incrementally (sherpa)."""
        return hasattr(self.backend, "create_stream")

    def listen(self) -> str:
        """Block until wakeword fires + command finishes, then transcribe."""
        if self._wake_detector is None:
            return ""

        # Stop any previous preview thread before starting new one
        self._stop_preview.set()
        old = self._preview_thread
        if old is not None and old.is_alive():
            old.join(timeout=1.0)

        self._stop_preview.clear()
        incremental = self._supports_incremental
        self._stream_result = ""
        self._final_audio = None
        target = self._stream_feed_worker if incremental else self._preview_worker
        self._preview_thread = threading.Thread(target=target, daemon=True)
        self._preview_thread.start()

        # In dialogue mode the wait must be bounded: dialogue mode auto-exits
        # after its timeout (releasing _command_ready via _finish_recording),
        # so without a timeout here the main loop would block forever and even
        # the wakeword could never fire again.
        timeout = None
        if self._wake_detector.in_dialogue:
            timeout = self._wake_detector.dialogue_timeout + 1.0
        audio = self._wake_detector.wait_for_command(timeout=timeout)

        # Block wakeword re-trigger while we transcribe.  brain.py also
        # calls set_processing(True) later, but this closes the gap
        # between _finish_recording() (IDLE) and brain's set_processing.
        if self._wake_detector is not None:
            self._wake_detector.set_processing(True)

        try:
            if incremental:
                # Hand the final buffer to the feeder so the utterance tail
                # (after its last poll) is not lost before it finalizes.
                self._final_audio = audio
            self._stop_preview.set()
            if self._preview_thread:
                self._preview_thread.join(timeout=1.0)

            if len(audio) < self.sample_rate * 0.15:
                return ""

            if incremental:
                text = (self._stream_result or "").strip()
                if text:
                    print(f"  [STT] Streaming result: {text}")
                    if self._wake_detector is not None:
                        text = self._wake_detector.strip_wakeword(text)
                    return text
                # Nothing recognized incrementally — fall through to a full pass.

            # Check if streaming preview is fresh enough to use
            preview_text = self._maybe_preview(audio)
            if preview_text:
                print(f"  [STT] Preview hit: {preview_text}")
                if self._wake_detector is not None:
                    preview_text = self._wake_detector.strip_wakeword(preview_text)
                return preview_text

            text = self._transcribe_full(audio)
            # Retry with high quality if fast pass returned nothing
            if not text.strip() and (self.beam_size < 5 or self.best_of < 5):
                saved_beam, saved_best = self.beam_size, self.best_of
                self.beam_size, self.best_of = 5, 5
                try:
                    text = self._transcribe_full(audio)
                finally:
                    self.beam_size, self.best_of = saved_beam, saved_best
            if self._wake_detector is not None:
                text = self._wake_detector.strip_wakeword(text)
            return text
        finally:
            # Release processing so brain.py can re-set it if needed.
            # brain.py also calls set_processing(True) after this returns,
            # but releasing here ensures we never deadlock if text is empty.
            if self._wake_detector is not None:
                self._wake_detector.set_processing(False)

    def _stream_feed_worker(self):
        """Feed the recording into a sherpa stream incrementally while it is
        being captured, so the full-length transcript is ready the moment
        recording ends (no 3s preview truncation, no post-recording decode).
        """
        try:
            stream = self.backend.create_stream()
        except Exception:
            self._stream_result = ""
            return
        pushed = 0
        result = ""
        while not self._stop_preview.is_set():
            if self._wake_detector is None:
                time.sleep(0.1)
                continue
            buf = self._wake_detector.get_command_buffer_copy()
            if len(buf) > pushed:
                self._feed_chunk(stream, buf, pushed)
                pushed = len(buf)
                result = self.backend.stream_result(stream)
            else:
                time.sleep(0.15)
        # Final catch-up: replay any audio captured after our last poll (the
        # main thread stashes the finished buffer in _final_audio).
        final = self._final_audio
        if final is None:
            if self._wake_detector is not None:
                final = self._wake_detector.get_command_buffer_copy()
        if final is not None and len(final) > pushed:
            self._feed_chunk(stream, final, pushed)
            pushed = len(final)
        try:
            self.backend.finish_stream(stream)
            result = self.backend.stream_result(stream)
        except Exception:
            pass
        self._stream_result = result

    def _feed_chunk(self, stream, buf: np.ndarray, offset: int):
        new = buf[offset:]
        if len(new) == 0:
            return
        audio = new.astype(np.float32) / 32768.0
        self.backend.feed_stream(stream, audio, self.sample_rate)
        self.backend.decode_stream(stream)

    def _preview_worker(self):
        """Background: transcribe last 3s every 500ms with beam=2 for fast preview."""
        while not self._stop_preview.is_set():
            time.sleep(0.5)
            if self._stop_preview.is_set():
                break
            if self._wake_detector is None:
                continue
            buffer_audio = self._wake_detector.get_command_buffer_copy()
            if len(buffer_audio) < self.sample_rate * 0.3:
                continue
            preview_samples = min(len(buffer_audio), int(self.sample_rate * 3))
            preview_audio = buffer_audio[-preview_samples:]
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav_path = f.name
            try:
                sf.write(wav_path, preview_audio, self.sample_rate)
                result = self.backend.transcribe(
                    wav_path, beam_size=2, best_of=2,
                    temperature=0.0, max_context=8,
                )
                text = result.text.strip()
                if text and len(text) > 2:
                    with self._preview_lock:
                        self._last_preview_text = text
                        self._last_preview_len = len(buffer_audio)
                        self._last_preview_time = time.time()
                        print(f"\r  Preview: {text}...", end="", flush=True)
            except Exception as e:
                print(f"[STT] Preview error: {e}")
            finally:
                try:
                    os.unlink(wav_path)
                except Exception:
                    pass

    def _maybe_preview(self, audio: np.ndarray) -> Optional[str]:
        """Return preview text if it's fresh enough, else None."""
        with self._preview_lock:
            if self._last_preview_text:
                preview_age = time.time() - self._last_preview_time
                audio_growth = len(audio) - self._last_preview_len
                if preview_age < 1.0 and audio_growth < self.sample_rate * 0.5:
                    text = self._last_preview_text
                    self._last_preview_text = ""
                    return text
        return None

    def _transcribe_full(self, audio: np.ndarray) -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = f.name
        try:
            sf.write(wav_path, audio, self.sample_rate)
            t0 = time.perf_counter()
            result = self.backend.transcribe(
                wav_path,
                beam_size=self.beam_size,
                best_of=self.best_of,
                temperature=self.temperature,
                max_context=self.max_context,
            )
            elapsed = (time.perf_counter() - t0) * 1000
            print(f"  [STT] {elapsed:.0f}ms ({result.backend})")
            return result.text.strip()
        finally:
            try:
                os.unlink(wav_path)
            except Exception:
                pass

    def transcribe_file(self, path: str) -> str:
        result = self.backend.transcribe(
            path,
            beam_size=self.beam_size,
            best_of=self.best_of,
            temperature=self.temperature,
            max_context=self.max_context,
        )
        return result.text.strip()

    def warmup(self):
        print("[STT] Warming up...")
        dummy = np.zeros(self.sample_rate, dtype=np.int16)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = f.name
        try:
            sf.write(wav_path, dummy, self.sample_rate)
            self.backend.transcribe(wav_path, beam_size=1, best_of=1)
            print("[STT] Warmed up")
        finally:
            try:
                os.unlink(wav_path)
            except Exception:
                pass


_global_stt: Optional[OptimizedSTT] = None


def listen() -> str:
    global _global_stt
    if _global_stt is None:
        return ""
    return _global_stt.listen()


def warmup_whisper():
    global _global_stt
    if _global_stt is None:
        return
    _global_stt.warmup()


def download_models():
    import urllib.request
    models = {
        "ggml-large-v3-turbo.bin": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin",
        "ggml-distil-large-v3.bin": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-distil-large-v3.bin",
        "ggml-silero-v5.1.2.bin": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-silero-v5.1.2.bin",
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in models.items():
        path = MODEL_DIR / name
        if path.exists():
            print(f"[STT] {name} already exists")
            continue
        print(f"[STT] Downloading {name}...")
        try:
            urllib.request.urlretrieve(url, path)
            print(f"[STT] Done: {path}")
        except Exception as e:
            print(f"[STT] Failed to download {name}: {e}")


def ensure_models():
    if not MODEL_PRIMARY.exists() and not MODEL_FAST.exists():
        print("[STT] No Whisper models found. Downloading...")
        download_models()
    elif not MODEL_PRIMARY.exists() and MODEL_FAST.exists():
        print("[STT] Primary model missing. Downloading...")
        import urllib.request
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin"
        path = MODEL_DIR / "ggml-large-v3-turbo.bin"
        try:
            urllib.request.urlretrieve(url, path)
            print(f"[STT] Done: {path}")
        except Exception as e:
            print(f"[STT] Failed to download primary model: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("UNOQ Optimized STT - Test Mode")
    print("=" * 60)
    ensure_models()
    print("Wakeword-only mode. Say 'hey jarvis' to activate.")


__all__ = [
    "listen",
    "warmup_whisper",
    "OptimizedSTT",
    "ensure_models",
    "download_models",
]
