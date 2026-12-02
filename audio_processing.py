"""
audio_processing.py — Hybrid AEC/NS/AGC middleware for UNOQ.

Sits between the microphone and all downstream consumers (whisper, rolling
buffer). Transparently applies acoustic echo cancellation, noise suppression,
and automatic gain control so that music/TTS played through the speaker does
not leak into the speech recognizer.

Uses hybrid approach:
- Linux with PulseAudio/PipeWire: System-level AEC (best)
- Mac/Other: Software AEC with pywebrtc-audio (fallback)
"""

import os

import numpy as np

WEBRTC_FRAME_SIZE = 160
SAMPLE_RATE = 16000

try:
    from audio_aec import HybridAEC, get_hybrid_aec
    _HAS_HYBRID_AEC = True
except ImportError:
    _HAS_HYBRID_AEC = False
    print("[audio_processing] No AEC available — pass-through mode")


class AudioProcessor:

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        stream_delay_ms: int = 0,
        noise_suppression: bool = True,
        ns_level: int = 0,
    ):
        self.sample_rate = sample_rate
        self._stream_delay_ms = stream_delay_ms

        self._noise_suppression = noise_suppression
        self._ns_level = ns_level

        # Try hybrid AEC first (system-level on Linux, software on Mac)
        self._hybrid_aec = None
        if not os.environ.get("UNOQ_DISABLE_AEC") and _HAS_HYBRID_AEC:
            try:
                self._hybrid_aec = get_hybrid_aec(stream_delay_ms,
                                                  noise_suppression=noise_suppression,
                                                  ns_level=ns_level)
                if self._hybrid_aec.using_system_aec:
                    print("[audio_processing] Using system-level AEC (PulseAudio/PipeWire)")
                else:
                    print("[audio_processing] Using software AEC (pywebrtc-audio)")
            except Exception as e:
                print(f"[audio_processing] Hybrid AEC init failed: {e}")

    @property
    def enabled(self) -> bool:
        if os.environ.get("UNOQ_DISABLE_AEC"):
            return False
        return self._hybrid_aec is not None and self._hybrid_aec.available

    @property
    def using_system_aec(self) -> bool:
        return self._hybrid_aec is not None and self._hybrid_aec.using_system_aec

    @property
    def aec_device_name(self):
        """Get device name to use for mic recording (for system AEC)."""
        if self._hybrid_aec is not None and self._hybrid_aec.using_system_aec:
            return self._hybrid_aec.device_name
        return None

    @property
    def aec_device_index(self):
        """Get sounddevice index for AEC device (for system AEC)."""
        if self._hybrid_aec is not None and self._hybrid_aec.using_system_aec:
            return self._hybrid_aec.get_device_index()
        return None

    @property
    def ref_buffer_size(self) -> int:
        """Current ref buffer depth (software AEC only)."""
        if self._hybrid_aec is not None:
            return self._hybrid_aec.ref_buffer_size
        return 0

    def set_stream_delay(self, delay_ms: int):
        self._stream_delay_ms = delay_ms
        if self._hybrid_aec is not None:
            self._hybrid_aec.set_stream_delay(delay_ms)

    def push_reference(self, pcm_int16: np.ndarray):
        if not self.enabled or len(pcm_int16) == 0:
            return
        
        # Delegate to hybrid AEC (handles both system and software modes)
        if self._hybrid_aec is not None and self._hybrid_aec.available:
            self._hybrid_aec.push_reference(pcm_int16)
            return

    def clear_reference(self):
        if self._hybrid_aec is not None and self._hybrid_aec.available:
            self._hybrid_aec.clear_reference()

    def process_frame(self, mic_frame: np.ndarray) -> np.ndarray:
        if not self.enabled or len(mic_frame) == 0:
            return mic_frame

        # Delegate to hybrid AEC (handles both system and software modes)
        if self._hybrid_aec is not None and self._hybrid_aec.available:
            return self._hybrid_aec.process_frame(mic_frame)

        # No AEC available — return unprocessed
        return mic_frame

    def process_chunk(self, mic_chunk: np.ndarray, ref_chunk: np.ndarray) -> np.ndarray:
        if not self.enabled or len(mic_chunk) == 0:
            return mic_chunk
        
        # Delegate to hybrid AEC
        if self._hybrid_aec is not None and self._hybrid_aec.available:
            return self._hybrid_aec.process_frame(mic_chunk)
        
        # No AEC available — return unprocessed
        return mic_chunk

    def reset(self):
        if self._hybrid_aec is not None:
            self._hybrid_aec.reset()
        self.clear_reference()


_global_processor: AudioProcessor | None = None


def get_audio_processor(noise_suppression: bool = True, ns_level: int = 0) -> AudioProcessor:
    global _global_processor
    if _global_processor is None:
        _global_processor = AudioProcessor(noise_suppression=noise_suppression,
                                           ns_level=ns_level)
    return _global_processor
