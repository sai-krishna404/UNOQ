"""
stt_backends.py — Abstract STT backend with Metal (Mac), QNN (UNO Q), and CPU implementations.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
import platform
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Tuple
import numpy as np

import soundfile as sf


# ──────────────────────────────────────────────────────────────────────────────
# Data Classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class STTResult:
    text: str
    latency_ms: float
    used_vad: bool
    backend: str


@dataclass
class AudioChunk:
    """Audio chunk with timing info."""
    data: np.ndarray          # int16, mono, 16kHz
    start_ms: float           # Start time in milliseconds
    duration_ms: float        # Duration in milliseconds


# ──────────────────────────────────────────────────────────────────────────────
# Abstract Backend
# ──────────────────────────────────────────────────────────────────────────────

class STTBackend(ABC):
    """Abstract base class for STT backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend identifier."""
        pass

    @property
    @abstractmethod
    def supports_streaming(self) -> bool:
        """Whether backend supports incremental/streaming decode."""
        pass

    @abstractmethod
    def transcribe(self, audio_path: str, **kwargs) -> STTResult:
        """Transcribe a complete audio file."""
        pass

    @abstractmethod
    def transcribe_chunked(self, audio_path: str, chunk_duration_ms: int = 1500, **kwargs) -> List[STTResult]:
        """Transcribe audio in chunks (for streaming-like behavior)."""
        pass

    @abstractmethod
    def warmup(self) -> None:
        """Warm up the model (load into memory)."""
        pass


# ──────────────────────────────────────────────────────────────────────────────
# whisper.cpp Base (shared logic)
# ──────────────────────────────────────────────────────────────────────────────

class WhisperCppBase(STTBackend):
    """Base class for whisper.cpp backends."""

    def __init__(
        self,
        whisper_cli: str,
        model_path: str,
        vad_model_path: Optional[str] = None,
        language: str = "en",
        beam_size: int = 5,
        best_of: int = 5,
        temperature: float = 0.0,
        max_context: int = 16,
        enable_vad: bool = True,
        vad_threshold: float = 0.5,
        n_threads: int = 4,
        use_gpu: bool = True,
    ):
        self.whisper_cli = whisper_cli
        self.model_path = model_path
        self.vad_model_path = vad_model_path
        self.language = language
        self.beam_size = beam_size
        self.best_of = best_of
        self.temperature = temperature
        self.max_context = max_context
        self.enable_vad = enable_vad
        self.vad_threshold = vad_threshold
        self.n_threads = n_threads
        self.use_gpu = use_gpu

        self._warmup_done = False
        self._warmup_lock = threading.Lock()

    def _build_base_args(self) -> List[str]:
        """Build common whisper.cpp arguments."""
        args = [
            "-m", self.model_path,
            "-l", self.language,
            "-bs", str(self.beam_size),
            "-bo", str(self.best_of),
            "-tp", str(self.temperature),
            "-mc", str(self.max_context),
            "-t", str(self.n_threads),
            "-nt",        # No timestamps (faster)
            "-np",        # No prints (faster)
        ]

        if self.enable_vad and self.vad_model_path:
            args.extend(["--vad", "-vm", self.vad_model_path, "-vt", str(self.vad_threshold)])

        return args

    def _run_whisper(self, audio_path: str, extra_args: List[str] = None) -> Tuple[str, float]:
        """Run whisper.cpp and return (text, latency_ms)."""
        base_args = self._build_base_args()
        if extra_args:
            base_args.extend(extra_args)

        cmd = [self.whisper_cli] + base_args + ["-f", audio_path]

        t0 = time.perf_counter()
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        latency_ms = (time.perf_counter() - t0) * 1000

        if result.returncode != 0:
            raise RuntimeError(f"whisper.cpp failed: {result.stderr}")

        text = self._parse_output(result.stdout)
        return text, latency_ms

    def _parse_output(self, stdout: str) -> str:
        """Extract clean text from whisper.cpp stdout."""
        text = ""
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("["):
                end = line.find("]")
                if end != -1:
                    line = line[end + 1:].strip()
            text += line + " "
        return text.strip()

    def warmup(self) -> None:
        with self._warmup_lock:
            if self._warmup_done:
                return
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                silence = np.zeros(1600, dtype=np.int16)
                sf.write(f.name, silence, 16000)
                try:
                    self._run_whisper(f.name)
                    self._warmup_done = True
                    print(f"[STT] {self.name} backend warmed up")
                except Exception as e:
                    print(f"[STT] Warmup failed: {e}")
                finally:
                    try:
                        os.unlink(f.name)
                    except Exception:
                        pass

    def transcribe(self, audio_path: str, **kwargs) -> STTResult:
        text, latency = self._run_whisper(audio_path)
        return STTResult(
            text=text,
            latency_ms=latency,
            used_vad=self.enable_vad,
            backend=self.name,
        )

    def transcribe_chunked(self, audio_path: str, chunk_duration_ms: int = 1500, **kwargs) -> List[STTResult]:
        """Process audio in overlapping chunks for near-realtime feel."""
        results = []
        info = sf.info(audio_path)
        duration_ms = info.duration * 1000
        sample_rate = info.samplerate

        # Load full audio
        audio, _ = sf.read(audio_path, dtype='int16')
        if audio.ndim > 1:
            audio = audio[:, 0]  # Mono

        chunk_samples = int(sample_rate * chunk_duration_ms / 1000)
        overlap_samples = int(sample_rate * 100 / 1000)  # 100ms overlap

        for start in range(0, len(audio), chunk_samples - overlap_samples):
            end = min(start + chunk_samples, len(audio))
            if end - start < sample_rate * 0.3:  # Skip chunks < 300ms
                continue

            chunk = audio[start:end]
            start_ms = start / sample_rate * 1000

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                sf.write(f.name, chunk, sample_rate)
                try:
                    text, latency = self._run_whisper(f.name)
                    if text:
                        results.append(STTResult(
                            text=text,
                            latency_ms=latency,
                            used_vad=self.enable_vad,
                            backend=self.name,
                        ))
                finally:
                    try:
                        os.unlink(f.name)
                    except Exception:
                        pass

        return results


# ──────────────────────────────────────────────────────────────────────────────
# Metal Backend (macOS)
# ──────────────────────────────────────────────────────────────────────────────

class MetalBackend(WhisperCppBase):
    """whisper.cpp with Metal GPU acceleration (Apple Silicon)."""

    @property
    def name(self) -> str:
        return "metal"

    @property
    def supports_streaming(self) -> bool:
        return True  # Via chunked processing

    def __init__(self, **kwargs):
        # Auto-detect paths on macOS
        base = Path(__file__).parent / "whisper.cpp"
        whisper_cli = kwargs.pop("whisper_cli", str(base / "build" / "bin" / "whisper-cli"))
        model_path = kwargs.pop("model_path", str(base / "models" / "ggml-large-v3-turbo.bin"))
        vad_model_path = kwargs.pop("vad_model_path", str(base / "models" / "ggml-silero-v5.1.2.bin"))

        # Check if files exist
        if not Path(whisper_cli).exists():
            raise FileNotFoundError(f"whisper-cli not found at {whisper_cli}. Run build first.")
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found at {model_path}")

        # Handle VAD model path (can be None)
        if vad_model_path is not None:
            if not Path(vad_model_path).exists():
                # Try to download VAD model
                vad_model_path = self._ensure_vad_model(base)
                if vad_model_path is None or not Path(vad_model_path).exists():
                    vad_model_path = None
        else:
            vad_model_path = None

        super().__init__(
            whisper_cli=whisper_cli,
            model_path=model_path,
            vad_model_path=vad_model_path,
            use_gpu=True,
            **kwargs,
        )

    def _ensure_vad_model(self, base: Path) -> Optional[str]:
        """Download Silero VAD model if missing."""
        vad_path = base / "models" / "ggml-silero-v5.1.2.bin"
        if vad_path.exists():
            return str(vad_path)

        try:
            script = base / "models" / "download-vad-model.sh"
            if script.exists():
                subprocess.run([str(script)], cwd=base / "models", check=True, timeout=60)
                if vad_path.exists():
                    return str(vad_path)
        except Exception:
            pass
        return None

    def warmup(self) -> None:
        with self._warmup_lock:
            if self._warmup_done:
                return
            # Create 100ms silence for warmup
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                silence = np.zeros(1600, dtype=np.int16)
                sf.write(f.name, silence, 16000)
                try:
                    self._run_whisper(f.name)
                    self._warmup_done = True
                    print(f"[STT] {self.name} backend warmed up")
                except Exception as e:
                    print(f"[STT] Warmup failed: {e}")
                finally:
                    try:
                        os.unlink(f.name)
                    except Exception:
                        pass


# ──────────────────────────────────────────────────────────────────────────────
# QNN Backend (UNO Q - Qualcomm Hexagon NPU)
# ──────────────────────────────────────────────────────────────────────────────

class QNNBackend(WhisperCppBase):
    """whisper.cpp with QNN HTP acceleration (Qualcomm Snapdragon/QRB2210)."""

    @property
    def name(self) -> str:
        return "qnn-htp"

    @property
    def supports_streaming(self) -> bool:
        return True

    def __init__(self, **kwargs):
        # Paths for UNO Q deployment
        base = Path(kwargs.pop("base_path", "/opt/unoq"))
        whisper_cli = kwargs.pop("whisper_cli", str(base / "whisper.cpp" / "build" / "bin" / "whisper-cli"))
        model_path = kwargs.pop("model_path", str(base / "models" / "ggml-distil-large-v3-q4_k_m.bin"))
        vad_model_path = kwargs.pop("vad_model_path", str(base / "models" / "ggml-silero-v5.1.2.bin"))

        # QNN SDK environment
        qnn_sdk = os.environ.get("QAIRT_SDK_ROOT", "/opt/qairt")
        os.environ.setdefault("LD_LIBRARY_PATH", f"{qnn_sdk}/lib/aarch64-linux-gnu:{os.environ.get('LD_LIBRARY_PATH', '')}")

        super().__init__(
            whisper_cli=whisper_cli,
            model_path=model_path,
            vad_model_path=vad_model_path if vad_model_path and Path(vad_model_path).exists() else None,
            use_gpu=True,  # QNN backend uses GPU/NPU
            **kwargs,
        )

    def _build_base_args(self) -> List[str]:
        args = super()._build_base_args()
        # QNN-specific flags for whisper.cpp (-fa enables flash attention;
        # -ng would disable the GPU, so it must not be passed)
        args.append("-fa")
        return args

    def warmup(self) -> None:
        with self._warmup_lock:
            if self._warmup_done:
                return
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                silence = np.zeros(1600, dtype=np.int16)
                sf.write(f.name, silence, 16000)
                try:
                    self._run_whisper(f.name)
                    self._warmup_done = True
                    print(f"[STT] {self.name} backend warmed up")
                except Exception as e:
                    print(f"[STT] QNN warmup failed: {e}")
                finally:
                    try:
                        os.unlink(f.name)
                    except Exception:
                        pass


# ──────────────────────────────────────────────────────────────────────────────
# Vulkan Backend (UNO Q - Mesa Turnip / Adreno 702 GPU)
# ──────────────────────────────────────────────────────────────────────────────

class VulkanBackend(WhisperCppBase):
    """whisper.cpp compiled with -DGGML_VULKAN=ON, running on the Adreno GPU.

    whisper.cpp has no partial layer offload (-ngl is llama.cpp only): the
    Vulkan build runs the whole pipeline on the GPU automatically. Tuning is
    limited to flash attention (-fa) and thread count.
    """

    @property
    def name(self) -> str:
        return "vulkan"

    @property
    def supports_streaming(self) -> bool:
        return True

    def __init__(self, **kwargs):
        base = Path(__file__).parent / "whisper.cpp"
        whisper_cli = kwargs.pop("whisper_cli", str(base / "build-vk" / "bin" / "whisper-cli"))
        model_path = kwargs.pop("model_path", str(base / "models" / "ggml-large-v3-turbo-q5_0.bin"))
        vad_model_path = kwargs.pop("vad_model_path", str(base / "models" / "ggml-silero-v5.1.2.bin"))
        flash_attn = kwargs.pop("flash_attn", True)

        if not Path(whisper_cli).exists():
            raise FileNotFoundError(
                f"Vulkan whisper-cli not found at {whisper_cli}. "
                f"Build with: cmake -B build-vk -DGGML_VULKAN=ON && cmake --build build-vk --target whisper-cli"
            )

        self.flash_attn = flash_attn
        super().__init__(
            whisper_cli=whisper_cli,
            model_path=model_path,
            vad_model_path=vad_model_path if vad_model_path and Path(vad_model_path).exists() else None,
            use_gpu=True,
            **kwargs,
        )

    def _build_base_args(self) -> List[str]:
        args = super()._build_base_args()
        if self.flash_attn:
            args.append("-fa")
        return args


# ──────────────────────────────────────────────────────────────────────────────
# CPU Fallback Backend
# ──────────────────────────────────────────────────────────────────────────────

class CPUBackend(WhisperCppBase):
    """whisper.cpp CPU-only fallback (NEON on ARM, AVX2 on x86)."""

    @property
    def name(self) -> str:
        return "cpu"

    @property
    def supports_streaming(self) -> bool:
        return True

    def __init__(self, **kwargs):
        base = Path(__file__).parent / "whisper.cpp"
        whisper_cli = kwargs.pop("whisper_cli", str(base / "build" / "bin" / "whisper-cli"))
        model_path = kwargs.pop("model_path", str(base / "models" / "ggml-large-v3-turbo.bin"))
        vad_model_path = kwargs.pop("vad_model_path", str(base / "models" / "ggml-silero-v5.1.2.bin"))

        super().__init__(
            whisper_cli=whisper_cli,
            model_path=model_path,
            vad_model_path=vad_model_path if vad_model_path and Path(vad_model_path).exists() else None,
            use_gpu=False,
            **kwargs,
        )

    def _build_base_args(self) -> List[str]:
        args = super()._build_base_args()
        args.append("-ng")  # Disable GPU
        return args


# ──────────────────────────────────────────────────────────────────────────────
# Sherpa-onnx Backend (UNO Q - fast CPU streaming STT)
# ──────────────────────────────────────────────────────────────────────────────

class SherpaBackend(STTBackend):
    """sherpa-onnx streaming zipformer transducer, pure CPU.

    The Adreno 702 GPU hangs on ggml-vulkan compute (Turnip/msm driver fault),
    so on-device latency needs a fast CPU engine. Streaming zipformer "kroko"
    reaches ~1.5s decode for a 3s command on QRB2210, well under the 2s
    budget. A short pre-roll of silence is fed first so the streaming
    encoder doesn't drop the leading words of the utterance.
    """

    MODEL_DIR = (
        Path(__file__).parent
        / "models"
        / "sherpa"
        / "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"
    )

    @property
    def name(self) -> str:
        return "sherpa"

    @property
    def model_path(self) -> str:
        return str(self.MODEL_DIR)

    @property
    def supports_streaming(self) -> bool:
        return True

    def __init__(
        self,
        model_dir: Optional[str] = None,
        num_threads: int = None,
        preroll_ms: int = 1000,
        **kwargs,
    ):
        try:
            import sherpa_onnx
        except ImportError as e:
            raise RuntimeError("sherpa-onnx not installed. Run: pip install sherpa-onnx") from e

        if num_threads is None:
            num_threads = int(os.environ.get("SHERPA_STT_THREADS", "4"))
        self._sherpa_onnx = sherpa_onnx
        self.num_threads = num_threads
        self.preroll_ms = preroll_ms
        self._lock = threading.Lock()

        model_dir = Path(model_dir or self.MODEL_DIR)
        if not model_dir.is_dir():
            raise FileNotFoundError(f"sherpa model dir not found at {model_dir}")

        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(model_dir / "tokens.txt"),
            encoder=str(model_dir / "encoder.onnx"),
            decoder=str(model_dir / "decoder.onnx"),
            joiner=str(model_dir / "joiner.onnx"),
            num_threads=num_threads,
            sample_rate=16000,
            feature_dim=80,
        )

    def _decode(self, audio: np.ndarray, sample_rate: int) -> str:
        rec = self.recognizer
        s = rec.create_stream()
        s.accept_waveform(sample_rate, audio)
        s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        return rec.get_result(s).strip()

    # ── Incremental (streaming) API ────────────────────────────────────────
    # Lets the caller feed recorded audio into a single stream as it is being
    # captured, so the full-length transcript is ready when recording ends
    # (no re-decode, no 3s preview truncation).

    def create_stream(self):
        return self.recognizer.create_stream()

    def feed_stream(self, stream, audio: np.ndarray, sample_rate: int):
        stream.accept_waveform(sample_rate, audio)

    def decode_stream(self, stream):
        while self.recognizer.is_ready(stream):
            self.recognizer.decode_stream(stream)

    def finish_stream(self, stream):
        stream.input_finished()
        self.decode_stream(stream)

    def stream_result(self, stream) -> str:
        return self.recognizer.get_result(stream).strip()

    def transcribe(self, audio_path: str, **kwargs) -> STTResult:
        t_read = time.perf_counter()
        audio, sr = sf.read(audio_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio[:, 0]
        if self.preroll_ms > 0:
            preroll = np.zeros(int(sr * self.preroll_ms / 1000), dtype=np.float32)
            audio = np.concatenate([preroll, audio])
        read_ms = (time.perf_counter() - t_read) * 1000

        t0 = time.perf_counter()
        with self._lock:
            text = self._decode(audio, sr)
        latency_ms = (time.perf_counter() - t0) * 1000
        if os.environ.get("SHERPA_STT_DEBUG"):
            print(f"  [STT] read={read_ms:.0f}ms decode={latency_ms:.0f}ms threads={self.num_threads} audio={len(audio)/sr:.1f}s")
        return STTResult(
            text=text,
            latency_ms=latency_ms,
            used_vad=False,
            backend=self.name,
        )

    def transcribe_chunked(self, audio_path: str, chunk_duration_ms: int = 1500, **kwargs) -> List[STTResult]:
        result = self.transcribe(audio_path, **kwargs)
        return [result] if result.text else []

    def warmup(self) -> None:
        with self._lock:
            silence = np.zeros(int(16000 * max(0.5, self.preroll_ms / 1000)), dtype=np.float32)
            self._decode(silence, 16000)
        print(f"[STT] {self.name} backend warmed up")


# ──────────────────────────────────────────────────────────────────────────────
# Backend Factory
# ──────────────────────────────────────────────────────────────────────────────

def create_backend(preferred: str = "auto", **kwargs) -> STTBackend:
    """
    Create the best available STT backend.
    
    Args:
        preferred: "auto", "metal", "qnn", "cpu"
        **kwargs: Passed to backend constructor
    
    Returns:
        Initialized STTBackend instance
    """
    system = platform.system().lower()
    machine = platform.machine().lower()

    # Auto-detect
    if preferred == "auto":
        if system == "darwin" and machine in ("arm64", "aarch64"):
            preferred = "metal"
        elif system == "linux" and machine in ("aarch64", "arm64"):
            # Check for QNN SDK
            if Path("/opt/qairt").exists() or os.environ.get("QAIRT_SDK_ROOT"):
                preferred = "qnn"
            elif SherpaBackend.MODEL_DIR.is_dir():
                preferred = "sherpa"
            elif Path(__file__).parent.joinpath("whisper.cpp", "build-vk", "bin", "whisper-cli").exists():
                preferred = "vulkan"
            else:
                preferred = "cpu"
        else:
            preferred = "cpu"

    backends = {
        "metal": MetalBackend,
        "qnn": QNNBackend,
        "vulkan": VulkanBackend,
        "sherpa": SherpaBackend,
        "cpu": CPUBackend,
    }

    if preferred not in backends:
        raise ValueError(f"Unknown backend: {preferred}. Available: {list(backends.keys())}")

    try:
        backend = backends[preferred](**kwargs)
        print(f"[STT] Using backend: {backend.name}")
        return backend
    except Exception as e:
        print(f"[STT] Failed to init {preferred}: {e}, falling back to CPU")
        if preferred != "cpu":
            return backends["cpu"](**kwargs)
        raise


# ──────────────────────────────────────────────────────────────────────────────
# Streaming Transcriber (High-level API)
# ──────────────────────────────────────────────────────────────────────────────

class StreamingTranscriber:
    """
    High-level streaming transcription with VAD and incremental results.
    
    Usage:
        transcriber = StreamingTranscriber()
        transcriber.start()
        while recording:
            transcriber.feed_audio(chunk)
            if transcriber.has_result():
                print(transcriber.get_result())
        transcriber.stop()
    """

    def __init__(
        self,
        backend: Optional[STTBackend] = None,
        chunk_duration_ms: int = 800,
        overlap_ms: int = 100,
        min_chunk_ms: int = 300,
        backend_kwargs: dict = None,
    ):
        self.backend = backend or create_backend(**(backend_kwargs or {}))
        self.chunk_duration_ms = chunk_duration_ms
        self.overlap_ms = overlap_ms
        self.min_chunk_ms = min_chunk_ms

        self._buffer: List[np.ndarray] = []
        self._buffer_lock = threading.Lock()
        self._results: List[STTResult] = []
        self._results_lock = threading.Lock()
        self._processing = False
        self._process_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._sample_rate = 16000

        # Warm up backend
        self.backend.warmup()

    def feed_audio(self, audio_chunk: np.ndarray) -> None:
        """Feed audio chunk (int16, mono, 16kHz)."""
        with self._buffer_lock:
            self._buffer.append(audio_chunk)

    def start(self) -> None:
        """Start background processing thread."""
        self._stop_event.clear()
        self._processing = True
        self._process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self._process_thread.start()

    def stop(self) -> None:
        """Stop processing and wait for thread."""
        self._stop_event.set()
        self._processing = False
        if self._process_thread:
            self._process_thread.join(timeout=5.0)

    def get_latest(self) -> Optional[STTResult]:
        """Get latest transcription result (non-blocking)."""
        with self._results_lock:
            if self._results:
                return self._results[-1]
        return None

    def get_results(self) -> List[STTResult]:
        """Get all new results since last call."""
        with self._results_lock:
            results = list(self._results)
            self._results.clear()
        return results

    def get_all(self) -> List[STTResult]:
        """Get all results so far (without clearing)."""
        with self._results_lock:
            return list(self._results)

    def clear_results(self) -> None:
        """Clear result history."""
        with self._results_lock:
            self._results.clear()

    def _process_loop(self) -> None:
        """Background loop that processes buffered audio."""
        while not self._stop_event.is_set():
            audio = None
            with self._buffer_lock:
                if self._buffer:
                    total_samples = sum(len(c) for c in self._buffer)
                    total_ms = total_samples / self._sample_rate * 1000
                    if total_ms >= self.min_chunk_ms:
                        audio = np.concatenate(self._buffer)
                        overlap_samples = int(self._sample_rate * self.overlap_ms / 1000)
                        if len(audio) > overlap_samples:
                            keep = audio[-overlap_samples:]
                            self._buffer = [keep]
                        else:
                            self._buffer = []

            if audio is None:
                time.sleep(0.05)
                continue

            # Process chunk (outside the lock so feed_audio never blocks)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                sf.write(f.name, audio, self._sample_rate)
                try:
                    results = self.backend.transcribe_chunked(
                        f.name,
                        chunk_duration_ms=self.chunk_duration_ms,
                    )
                    if results:
                        with self._results_lock:
                            self._results.extend(results)
                except Exception as e:
                    print(f"[STT] Processing error: {e}")
                finally:
                    try:
                        os.unlink(f.name)
                    except Exception:
                        pass


# ──────────────────────────────────────────────────────────────────────────────
# Convenience Functions
# ──────────────────────────────────────────────────────────────────────────────

def transcribe_file(audio_path: str, backend: str = "auto", **kwargs) -> STTResult:
    """One-shot file transcription with best available backend."""
    be = create_backend(preferred=backend, **kwargs)
    return be.transcribe(audio_path)


def create_streaming_transcriber(**kwargs) -> StreamingTranscriber:
    """Create a streaming transcriber with best available backend."""
    preferred = kwargs.pop("backend", "auto")
    # Separate backend kwargs from StreamingTranscriber kwargs
    backend_keys = {"backend", "preferred"}
    st_keys = {"chunk_duration_ms", "overlap_ms", "min_chunk_ms", "backend_kwargs"}
    backend_kwargs = {k: v for k, v in kwargs.items() if k not in st_keys}
    st_kwargs = {k: v for k, v in kwargs.items() if k not in backend_keys}
    backend = create_backend(preferred=preferred, **backend_kwargs)
    return StreamingTranscriber(backend=backend, **st_kwargs)