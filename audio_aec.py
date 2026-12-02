"""
audio_aec.py — Hybrid AEC solution for UNOQ.

Detects available audio stack and uses the best AEC method:
- Linux with PulseAudio/PipeWire: System-level AEC (best)
- Mac/Other: Software AEC with pywebrtc-audio (fallback)

Provides unified interface for AEC processing.
"""

import os
import time
import subprocess
import threading
from collections import deque
import numpy as np
from typing import Optional, Tuple, Callable

# Constants
SAMPLE_RATE = 16000
WEBRTC_FRAME_SIZE = 160


class SystemAEC:
    """System-level AEC using PulseAudio/PipeWire."""
    
    def __init__(self):
        self._available = False
        self._source_name = "aec_mic"
        self._pulse_module = None
        self._lock = threading.Lock()
        
        self._detect_and_enable()
    
    def _detect_and_enable(self):
        """Detect PulseAudio/PipeWire and enable AEC module."""
        try:
            # Check for PulseAudio
            result = subprocess.run(
                ["pactl", "info"],
                capture_output=True,
                text=True,
                timeout=2
            )
            if result.returncode == 0:
                print("[audio_aec] PulseAudio detected")
                self._enable_pulse_aec()
                return
            
            # Check for PipeWire
            result = subprocess.run(
                ["pw-cli", "list-objects"],
                capture_output=True,
                text=True,
                timeout=2
            )
            if result.returncode == 0:
                print("[audio_aec] PipeWire detected")
                self._enable_pipewire_aec()
                return
            
            print("[audio_aec] No PulseAudio/PipeWire found, using software AEC")
            
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            print(f"[audio_aec] Detection failed: {e}")
    
    def _enable_pulse_aec(self):
        """Enable PulseAudio echo cancellation module."""
        try:
            # Load echo cancellation module
            cmd = [
                "pactl", "load-module", "module-echo-cancel",
                f"source_name={self._source_name}",
                "aec_method=webrtc"
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            
            if result.returncode == 0:
                self._pulse_module = int(result.stdout.strip())
                self._available = True
                print(f"[audio_aec] PulseAudio AEC enabled (module {self._pulse_module})")
                print(f"[audio_aec] Use device '{self._source_name}' for echo-cancelled mic")
            else:
                print(f"[audio_aec] Failed to load PulseAudio AEC: {result.stderr}")
                
        except Exception as e:
            print(f"[audio_aec] PulseAudio AEC failed: {e}")
    
    def _enable_pipewire_aec(self):
        """Enable PipeWire echo cancellation module."""
        try:
            # Load echo cancellation module
            args = (
                f"{{ aec.method=webrtc "
                f"source.props={{ node.name={self._source_name} }} }}"
            )
            cmd = ["pw-cli", "load-module", "libpipewire-module-echo-cancel", args]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            
            if result.returncode == 0:
                self._available = True
                print(f"[audio_aec] PipeWire AEC enabled")
                print(f"[audio_aec] Use device '{self._source_name}' for echo-cancelled mic")
            else:
                print(f"[audio_aec] Failed to load PipeWire AEC: {result.stderr}")
                
        except Exception as e:
            print(f"[audio_aec] PipeWire AEC failed: {e}")
    
    @property
    def available(self) -> bool:
        return self._available
    
    @property
    def device_name(self) -> str:
        return self._source_name
    
    def get_device_index(self) -> Optional[int]:
        """Get sounddevice index for the AEC device."""
        if not self._available:
            return None
        
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            for i, dev in enumerate(devices):
                if self._source_name in dev.get("name", ""):
                    return i
        except Exception:
            pass
        return None
    
    def cleanup(self):
        """Unload AEC module."""
        if self._pulse_module is not None:
            try:
                subprocess.run(
                    ["pactl", "unload-module", str(self._pulse_module)],
                    capture_output=True,
                    timeout=2
                )
                print(f"[audio_aec] Unloaded PulseAudio AEC module {self._pulse_module}")
            except Exception:
                pass
            self._pulse_module = None
        self._available = False


class SoftwareAEC:
    """Software AEC using pywebrtc-audio."""
    
    def __init__(self, stream_delay_ms: int = 0, agc: bool = False,
                 noise_suppression: bool = True, ns_level: int = 0,
                 reset_threshold_db: float = -3.0,
                 reset_window_sec: float = 5.0,
                 reset_cooldown_sec: float = 30.0,
                 on_reset: Optional[Callable[[float, list[float], float, float], None]] = None):
        self._available = False
        self._proc = None
        self._stream_delay_ms = stream_delay_ms
        self._noise_suppression = noise_suppression
        self._ns_level = ns_level
        self._ref_buffer = deque(maxlen=500)
        self._ref_lock = threading.Lock()
        self._ref_remainder = np.array([], dtype=np.int16)
        self._max_ref_depth = max(50, int(stream_delay_ms / 10) + 10)

        # Adaptive reset: only reset when echo reduction degrades significantly.
        # Conservative defaults: -3dB threshold over 5s window, 30s cooldown.
        # Prevents music dynamics from needlessly resetting the filter.
        self._reset_threshold_db = reset_threshold_db
        self._reset_cooldown_sec = reset_cooldown_sec
        self._last_reset_time = time.monotonic() - reset_cooldown_sec
        self._reduction_ring = deque(
            maxlen=int(reset_window_sec * SAMPLE_RATE / WEBRTC_FRAME_SIZE)
        )
        self._reduction_lock = threading.Lock()
        self._on_reset_cb = on_reset

        self._init_webrtc(agc)
    
    def _init_webrtc(self, agc: bool = False):
        """Initialize WebRTC AEC."""
        try:
            import pywebrtc_audio
            self._proc = pywebrtc_audio.AudioProcessor(
                sample_rate=SAMPLE_RATE,
                num_channels=1,
                echo_cancellation=True,
                noise_suppression=self._noise_suppression,
                ns_level=self._ns_level,
                auto_gain_control=agc,
                high_pass_filter=True,
                stream_delay_ms=self._stream_delay_ms,
            )
            self._available = True
            print(f"[audio_aec] Software AEC enabled (delay={self._stream_delay_ms}ms, agc={agc}, ns={self._noise_suppression}, ns_level={self._ns_level})")
        except ImportError:
            print("[audio_aec] pywebrtc-audio not installed, AEC disabled")
        except Exception as e:
            print(f"[audio_aec] Software AEC init failed: {e}")
    
    @property
    def available(self) -> bool:
        return self._available
    
    @property
    def ref_buffer_size(self) -> int:
        with self._ref_lock:
            return len(self._ref_buffer)
    
    def push_reference(self, pcm_int16: np.ndarray):
        """Push reference signal (what's being played through speaker)."""
        if not self._available or len(pcm_int16) == 0:
            return
        
        with self._ref_lock:
            # Accumulate partial chunks
            if len(self._ref_remainder) > 0:
                pcm_int16 = np.concatenate([self._ref_remainder, pcm_int16])
                self._ref_remainder = np.array([], dtype=np.int16)
            
            # Split into WebRTC frame sizes
            for i in range(0, len(pcm_int16), WEBRTC_FRAME_SIZE):
                chunk = pcm_int16[i:i + WEBRTC_FRAME_SIZE]
                if len(chunk) < WEBRTC_FRAME_SIZE:
                    self._ref_remainder = chunk.copy()
                    break
                self._ref_buffer.append(chunk.copy())

            # Trim excess: keep ref depth pinned near stream_delay.
            # Prevents delay drift without resetting the adaptive filter.
            depth = len(self._ref_buffer)
            if depth > self._max_ref_depth:
                excess = depth - self._max_ref_depth
                for _ in range(excess):
                    self._ref_buffer.popleft()
    
    def clear_reference(self):
        """Clear reference buffer."""
        with self._ref_lock:
            self._ref_buffer.clear()
            self._ref_remainder = np.array([], dtype=np.int16)
    
    def process_frame(self, mic_frame: np.ndarray) -> np.ndarray:
        """Process mic frame with AEC."""
        if not self._available or len(mic_frame) == 0:
            return mic_frame

        # Get reference chunk — O(1) popleft
        ref = np.zeros(WEBRTC_FRAME_SIZE, dtype=np.int16)
        with self._ref_lock:
            if self._ref_buffer:
                depth = len(self._ref_buffer)
                ref = self._ref_buffer.popleft()
                if self._proc is not None:
                    delay_ms = min(depth * 10, 500)
                    self._proc.stream_delay_ms = delay_ms

        # Process with WebRTC
        clean = self._proc.process(mic_frame, ref)

        # Adaptive reset: track dB reduction and reset when it degrades
        mic_energy = float(np.mean(mic_frame.astype(np.float64) ** 2))
        clean_energy = float(np.mean(clean.astype(np.float64) ** 2))
        if mic_energy > 1.0 and clean_energy > 0.0:
            db = 10.0 * np.log10(clean_energy / mic_energy)
            with self._reduction_lock:
                self._reduction_ring.append(db)
                ring_full = len(self._reduction_ring) >= self._reduction_ring.maxlen
            if ring_full and time.monotonic() - self._last_reset_time >= self._reset_cooldown_sec:
                with self._reduction_lock:
                    avg_db = sum(self._reduction_ring) / len(self._reduction_ring)
                    if avg_db > self._reset_threshold_db:
                        ring_snapshot = list(self._reduction_ring)
                        print(f"[audio_aec] Adaptive reset: avg={avg_db:.1f}dB > {self._reset_threshold_db}dB")
                        self._proc.reset()
                        self._reduction_ring.clear()
                        self._last_reset_time = time.monotonic()
                        if self._on_reset_cb:
                            self._on_reset_cb(time.monotonic(), ring_snapshot, self._reset_threshold_db, avg_db)

        return clean
    
    def set_stream_delay(self, delay_ms: int):
        """Update stream delay."""
        self._stream_delay_ms = delay_ms
        if self._proc is not None:
            self._proc.stream_delay_ms = delay_ms
    
    def reset(self):
        """Reset AEC state."""
        if self._proc is not None:
            self._proc.reset()
        self.clear_reference()


class HybridAEC:
    """Hybrid AEC that uses system-level when available, software as fallback."""
    
    def __init__(self, stream_delay_ms: int = 0, agc: bool = False,
                 noise_suppression: bool = True, ns_level: int = 0,
                 on_reset: Optional[Callable[[float, list[float], float, float], None]] = None):
        self._system_aec = SystemAEC()
        self._software_aec = SoftwareAEC(stream_delay_ms, agc=agc,
                                         noise_suppression=noise_suppression,
                                         ns_level=ns_level, on_reset=on_reset)
        self._use_system = self._system_aec.available
        self._mic_remainder = np.array([], dtype=np.int16)
        self._webrtc_frame = WEBRTC_FRAME_SIZE
        
        if self._use_system:
            print("[audio_aec] Using system-level AEC (PulseAudio/PipeWire)")
        elif self._software_aec.available:
            print("[audio_aec] Using software AEC (pywebrtc-audio)")
        else:
            print("[audio_aec] No AEC available")
    
    @property
    def available(self) -> bool:
        return self._system_aec.available or self._software_aec.available
    
    @property
    def using_system_aec(self) -> bool:
        return self._use_system
    
    @property
    def ref_buffer_size(self) -> int:
        if self._use_system:
            return 0
        return self._software_aec.ref_buffer_size
    
    @property
    def device_name(self) -> Optional[str]:
        """Get device name to use for mic recording."""
        if self._use_system:
            return self._system_aec.device_name
        return None
    
    def get_device_index(self) -> Optional[int]:
        """Get sounddevice index for AEC device."""
        if self._use_system:
            return self._system_aec.get_device_index()
        return None
    
    def push_reference(self, pcm_int16: np.ndarray):
        """Push reference signal (only used by software AEC)."""
        if not self._use_system and self._software_aec.available:
            self._software_aec.push_reference(pcm_int16)
    
    def clear_reference(self):
        """Clear reference buffer."""
        if not self._use_system:
            self._software_aec.clear_reference()
    
    def process_frame(self, mic_frame: np.ndarray) -> np.ndarray:
        """Process mic frame with AEC."""
        if self._use_system:
            return mic_frame
        elif self._software_aec.available:
            if len(self._mic_remainder) > 0:
                mic_frame = np.concatenate([self._mic_remainder, mic_frame])
                self._mic_remainder = np.array([], dtype=np.int16)

            output_chunks = []
            for i in range(0, len(mic_frame), self._webrtc_frame):
                chunk = mic_frame[i:i + self._webrtc_frame]
                if len(chunk) < self._webrtc_frame:
                    self._mic_remainder = chunk.copy()
                    break
                clean = self._software_aec.process_frame(chunk)
                if len(clean) > 0:
                    output_chunks.append(clean)

            if output_chunks:
                return np.concatenate(output_chunks)
            return mic_frame
        return mic_frame
    
    def set_stream_delay(self, delay_ms: int):
        """Update stream delay (only affects software AEC)."""
        if not self._use_system:
            self._software_aec.set_stream_delay(delay_ms)
    
    def reset(self):
        """Reset AEC state."""
        if not self._use_system:
            self._software_aec.reset()
        self._mic_remainder = np.array([], dtype=np.int16)
    
    def cleanup(self):
        """Cleanup resources."""
        self._system_aec.cleanup()
        self._software_aec.reset()
        self._mic_remainder = np.array([], dtype=np.int16)


# Global instance
_global_aec: Optional[HybridAEC] = None


def get_hybrid_aec(stream_delay_ms: int = 0, agc: bool = False,
                   noise_suppression: bool = True, ns_level: int = 0,
                   on_reset: Optional[Callable[[float, list[float], float, float], None]] = None) -> HybridAEC:
    """Get or create global hybrid AEC instance."""
    global _global_aec
    if _global_aec is None:
        _global_aec = HybridAEC(stream_delay_ms, agc=agc,
                                noise_suppression=noise_suppression,
                                ns_level=ns_level, on_reset=on_reset)
    return _global_aec


def cleanup_aec():
    """Cleanup global AEC instance."""
    global _global_aec
    if _global_aec is not None:
        _global_aec.cleanup()
        _global_aec = None
