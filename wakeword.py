"""
wakeword.py — Continuous wakeword detection with openWakeWord.

Owns one persistent mic stream. When "hey_jarvis" is detected,
switches to recording mode on the same stream. Peak-relative VAD
detects end-of-speech. Signals main thread with command audio.
"""

import difflib
import time
import threading
import numpy as np
import sounddevice as sd
from collections import deque
from typing import Optional, List, Callable

try:
    import led_matrix
except Exception:
    led_matrix = None

import board_audio
import board_mic

SAMPLE_RATE = 16000
FRAME_SIZE = 480
OPENWAKE_FRAME = 1280

# Wakeword tokens for phonetic matching — no hardcoded spelling variants needed
WAKEWORD_TOKENS = ["hey", "jarvis"]
_WAKE_SIMILARITY_THRESHOLD = 0.5


class WakeWordDetector:
    """Always-on wakeword detector that transitions to command recording."""

    def __init__(
        self,
        audio_processor=None,
        model: str = "hey_jarvis",
        threshold: float = 0.30,
        preroll_sec: float = 0.3,
        cooldown_sec: float = 2.0,
        silence_sec: float = 1.5,
        min_speech_sec: float = 0.3,
        max_record_sec: float = 15.0,
        silence_ratio: float = 0.40,
        peak_window_sec: float = 2.0,
        device: Optional[int] = None,
        debug: bool = True,
    ):
        self._processor = audio_processor
        self._threshold = threshold
        self._threshold_music = 0.20
        self._threshold_quiet = 0.30
        self._threshold_voiceover = 0.30
        self._threshold_jarvis_voiceover = 0.25
        self._cooldown = cooldown_sec
        self._music_playing = False
        self._voice_over = False
        self._voice_over_fn: Optional[Callable[[], bool]] = None
        self._silence_sec = silence_sec
        self._min_speech_sec = min_speech_sec
        self._max_record_sec = max_record_sec
        self._silence_ratio = silence_ratio
        self._silence_ratio_music = 0.15  # tighter threshold when music plays (residual echo)
        self._device = device if device is not None else board_audio.get_input_device()
        if self._device is not None:
            print(f"[wakeword] Mic device: {self._device}")
        self._use_board_mic = board_mic.use_board_mic()
        if self._use_board_mic:
            print("[wakeword] Board mic mode (arecord hw:0,0 + HPF)")
        self._debug = debug
        self._cb_count = 0

        self._model = None
        self._model_name = model
        self._stream: Optional[sd.InputStream] = None
        self._state = "IDLE"
        self._processing = False
        self._lock = threading.Lock()

        preroll_frames = int(preroll_sec * SAMPLE_RATE / FRAME_SIZE)
        self._preroll: deque = deque(maxlen=preroll_frames)
        self._command_frames: List[np.ndarray] = []
        self._wake_buf = np.array([], dtype=np.int16)

        self._speech_started = False
        self._silence_counter = 0
        self._speech_counter = 0
        self._last_trigger = 0.0
        self._start_time = 0.0
        self._rec_peak_energy = 0.0
        peak_frames = int(peak_window_sec * SAMPLE_RATE / FRAME_SIZE)
        self._energy_ring: deque = deque(maxlen=peak_frames)
        self._baseline_energy = 0.0
        self._noise_streak = 0

        # Jarvis-only detection (without "hey")
        self._threshold_jarvis = 0.25
        self._threshold_jarvis_music = 0.20
        self._jarvis_frames = 0
        self._jarvis_min_frames = 2
        self._no_speech_cbs: List[Callable] = []

        self._command_ready = threading.Event()
        self._command_audio: Optional[np.ndarray] = None
        self._interrupt_cbs: List[Callable] = []
        self._detected_key: Optional[str] = None

        # Dialogue mode: skip wakeword, go straight to recording
        self._dialogue_mode = False
        self._dialogue_start = 0.0
        self._dialogue_timeout = 8.0  # seconds to wait for response
        self._dialogue_onset_frames = 0
        self._dialogue_onset_min = 2

        # Echo tail guard: after TTS voice-over ends, the speaker tail is still
        # audible on the mic. Block triggers briefly so it isn't captured.
        self._echo_guard_until = 0.0
        self._echo_guard_sec = 0.5

    def _open_stream(self, callback):
        """Sounddevice input when available, else the board arecord mic."""
        if self._use_board_mic:
            return board_mic.get_input_stream(
                samplerate=SAMPLE_RATE,
                blocksize=FRAME_SIZE,
                callback=callback,
            )
        return sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SIZE,
            dtype="int16",
            channels=1,
            device=self._device,
            latency="low",
            callback=callback,
        )

    def start(self):
        self._init_model()
        self._calibrate_baseline()
        self._stream = self._open_stream(self._audio_cb)
        self._stream.start()
        self._last_trigger = time.monotonic() - self._cooldown
        print("[wakeword] Listening for wake word...")

    def stop(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def set_processing(self, value: bool):
        self._processing = value

    def set_music_playing(self, playing: bool):
        """Switch threshold based on music playback state.
        Low threshold during music (voice buried), high when quiet."""
        if self._music_playing == playing:
            return
        self._music_playing = playing
        self._update_threshold()
        if self._debug:
            ratio = self._silence_ratio_music if playing else self._silence_ratio
            sil_sec = self._silence_sec * (0.6 if playing else 1.0)
            print(f"[wakeword] Music={'ON' if playing else 'OFF'} threshold={self._threshold} "
                  f"silence_ratio={ratio} silence_sec={sil_sec:.2f}")

    def set_voice_over(self, speaking: bool):
        """Switch threshold based on TTS voice-over playback.
        Voice over takes priority over music: use a low threshold so the
        wake word can fire and interrupt the voice over (barge-in)."""
        if self._voice_over == speaking:
            return
        prev = self._voice_over
        self._voice_over = speaking
        self._update_threshold()
        if prev and not speaking:
            self._echo_guard_until = time.monotonic() + self._echo_guard_sec
        if self._debug:
            print(f"[wakeword] VoiceOver={'ON' if speaking else 'OFF'} threshold={self._threshold}")

    def set_voice_over_source(self, fn: Callable[[], bool]):
        """Poll `fn()` each audio frame so TTS voice-over is detected even
        while the main thread is blocked (e.g. inside wait_until_done)."""
        self._voice_over_fn = fn

    def _update_threshold(self):
        if self._voice_over:
            self._threshold = self._threshold_voiceover
        elif self._music_playing:
            self._threshold = self._threshold_music
        else:
            self._threshold = self._threshold_quiet

    def _dialogue_onset_threshold(self) -> float:
        """Energy (mean square) above which the mic is hearing actual speech
        rather than ambient noise, used to start dialogue recording."""
        base = self._baseline_energy if self._baseline_energy > 0 else 500.0
        return max(1.15 * base, 250.0 ** 2)

    def enter_dialogue(self, timeout: float = 8.0):
        """Enter dialogue mode: skip wakeword, go straight to recording.
        Called after TTS prompts so the user can respond naturally."""
        self.reset_command()
        self._dialogue_mode = True
        self._dialogue_start = time.monotonic()
        self._dialogue_timeout = timeout
        self._dialogue_onset_frames = 0
        if self._debug:
            print(f"[wakeword] Dialogue mode ON (timeout={timeout}s)")

    @property
    def in_dialogue(self) -> bool:
        """True while dialogue mode is active (used to bound listen waits)."""
        return self._dialogue_mode

    @property
    def dialogue_timeout(self) -> float:
        return self._dialogue_timeout

    def exit_dialogue(self):
        """Exit dialogue mode, return to normal wakeword detection."""
        self._dialogue_mode = False
        if self._debug:
            print("[wakeword] Dialogue mode OFF")

    def reset_command(self):
        """Drop any stale/echo-triggered command so the next listen waits
        for fresh speech. Aborts any recording in progress."""
        with self._lock:
            self._command_audio = None
            self._command_frames = []
        self._command_ready.clear()
        if self._state == "RECORDING":
            self._state = "IDLE"
        self._speech_started = False
        self._silence_counter = 0
        self._speech_counter = 0
        self._noise_streak = 0
        self._rec_peak_energy = 0.0
        self._wake_buf = np.array([], dtype=np.int16)
        self._detected_key = None
        if self._model is not None:
            try:
                self._model.reset()
            except Exception:
                pass

    def on_interrupt(self, cb: Callable):
        self._interrupt_cbs.append(cb)

    def on_no_speech(self, cb: Callable):
        """Fired when a trigger is abandoned as ambient noise / false alarm.
        Lets the caller undo side effects of on_interrupt (e.g. paused music)."""
        self._no_speech_cbs.append(cb)

    def wait_for_command(self, timeout: Optional[float] = None) -> np.ndarray:
        """Block until wakeword fires and command recording finishes."""
        self._command_ready.wait(timeout=timeout)
        self._command_ready.clear()
        with self._lock:
            if self._command_audio is not None and len(self._command_audio) > 0:
                return self._command_audio
        return np.array([], dtype=np.int16)

    def get_command_buffer_copy(self) -> np.ndarray:
        """Return a snapshot of the current command audio being recorded."""
        with self._lock:
            if self._command_frames:
                return np.concatenate(self._command_frames)
            return np.array([], dtype=np.int16)

    @staticmethod
    def strip_wakeword(text: str) -> str:
        """Remove wakeword from transcribed text using fuzzy phonetic matching."""
        if not text:
            return text
        lower = text.lower().strip().strip(".,!?;:")
        words = lower.split()
        # Try longest phrase match first ("hey jarvis")
        max_n = min(len(words), len(WAKEWORD_TOKENS))
        for n in range(max_n, 0, -1):
            if all(
                difflib.SequenceMatcher(None, words[i], WAKEWORD_TOKENS[i]).ratio()
                > _WAKE_SIMILARITY_THRESHOLD
                for i in range(n)
            ):
                return " ".join(words[n:])
        # Try matching single first word against any wakeword token
        # (handles "jarvis" without "hey")
        if words:
            for token in WAKEWORD_TOKENS:
                if difflib.SequenceMatcher(None, words[0], token).ratio() > _WAKE_SIMILARITY_THRESHOLD:
                    return " ".join(words[1:])
        return text

    def _calibrate_baseline(self):
        """Sample ambient noise for 0.5s to set baseline energy.
        Applies the same AEC/noise processing as the live stream so the
        baseline matches the signal detection actually runs on (raw mic
        baseline is inflated by speaker echo and makes VAD thresholds wrong)."""
        print("[wakeword] Calibrating ambient noise...", end="", flush=True)
        buf = np.array([], dtype=np.int16)
        needed = int(0.5 * SAMPLE_RATE)
        event = threading.Event()

        def _cal_cb(indata, frames_count, time_info, status):
            nonlocal buf
            pcm = indata[:, 0].copy()
            if self._processor and self._processor.enabled:
                processed = self._processor.process_frame(pcm)
                if len(processed) > 0:
                    pcm = processed
            buf = np.concatenate([buf, pcm])
            if len(buf) >= needed:
                event.set()

        cal_stream = self._open_stream(_cal_cb)
        cal_stream.start()
        event.wait(timeout=2.0)
        cal_stream.stop()
        cal_stream.close()

        if len(buf) > 0:
            self._baseline_energy = float(np.mean(buf.astype(np.float64) ** 2))
            rms = float(np.sqrt(self._baseline_energy))
            print(f" baseline={rms:.0f} rms")
        else:
            self._baseline_energy = 500.0
            print(" using default")

    def _init_model(self):
        try:
            import openwakeword
            openwakeword.utils.download_models()
            from openwakeword.model import Model
            kwargs = {"wakeword_models": [self._model_name], "inference_framework": "onnx"}
            try:
                kwargs["enable_speex_noise_suppression"] = True
                self._model = Model(**kwargs)
                print("[wakeword] Speex noise suppression enabled")
            except Exception:
                kwargs.pop("enable_speex_noise_suppression")
                self._model = Model(**kwargs)
            print(f"[wakeword] Model loaded: {self._model_name} (threshold={self._threshold})")
        except ImportError:
            raise RuntimeError("openwakeword not installed: pip install openwakeword")
        except Exception as e:
            raise RuntimeError(f"openwakeword init failed: {e}")

    def _audio_cb(self, indata, frames_count, time_info, status):
        try:
            pcm = indata[:, 0].copy()
            self._cb_count += 1

            # Apply AEC in ALL states — cancels echo before wakeword
            # detection (prevents music false triggers) and during
            # recording (clean audio for STT).
            if self._processor and self._processor.enabled:
                processed = self._processor.process_frame(pcm)
                if len(processed) > 0:
                    pcm = processed

            if self._state == "IDLE":
                self._idle_step(pcm)
            elif self._state == "RECORDING":
                self._recording_step(pcm)
        except Exception as e:
            import traceback
            print(f"\n[wakeword] CALLBACK ERROR: {e}", flush=True)
            traceback.print_exc()

    def _idle_step(self, pcm: np.ndarray):
        if self._processing and not self._dialogue_mode:
            return

        # Echo tail guard: right after TTS voice-over ends, the speaker tail is
        # still hitting the mic. Drop frames until the acoustic delay clears so
        # the TTS echo is never captured as speech or a wakeword.
        if time.monotonic() < self._echo_guard_until:
            return

        # Auto-detect TTS voice-over so barge-in thresholds apply even while
        # the main thread is blocked speaking (wait_until_done).
        if self._voice_over_fn is not None:
            try:
                speaking = bool(self._voice_over_fn())
                if speaking != self._voice_over:
                    prev = self._voice_over
                    self._voice_over = speaking
                    self._update_threshold()
                    if prev and not speaking:
                        self._echo_guard_until = time.monotonic() + self._echo_guard_sec
                    if self._debug:
                        print(f"[wakeword] VoiceOver={'ON' if speaking else 'OFF'} threshold={self._threshold}")
            except Exception:
                pass

        # Dialogue mode: skip wakeword, wait for speech onset, then record.
        # VAD-gated start means the TTS tail / ambient noise is not captured
        # as the reply — only the user's actual speech.
        if self._dialogue_mode:
            elapsed = time.monotonic() - self._dialogue_start
            if elapsed >= self._dialogue_timeout:
                if self._debug:
                    print("[wakeword] Dialogue timeout, back to wakeword")
                # Release any blocked wait_for_command() so the caller never
                # hangs the whole brain loop waiting for a reply that won't come.
                self._finish_recording()
            else:
                if not self._voice_over:
                    energy = float(np.mean(pcm.astype(np.float64) ** 2))
                    if energy > self._dialogue_onset_threshold():
                        self._dialogue_onset_frames += 1
                        if self._dialogue_onset_frames >= self._dialogue_onset_min:
                            if self._debug:
                                print(f"[wakeword] Dialogue onset (rms={np.sqrt(energy):.0f}), recording")
                            self._dialogue_onset_frames = 0
                            self._on_trigger(pcm)
                    else:
                        self._dialogue_onset_frames = 0
                self._preroll.append(pcm.copy())
                return

        # Track energy for VAD (also used for jarvis-only gating)
        frame_energy = float(np.mean(pcm.astype(np.float64) ** 2))
        if self._baseline_energy > 0:
            self._energy_ring.append(frame_energy / self._baseline_energy)

        self._wake_buf = np.concatenate([self._wake_buf, pcm])
        while len(self._wake_buf) >= OPENWAKE_FRAME:
            chunk = self._wake_buf[:OPENWAKE_FRAME]
            chunk_energy = float(np.mean(chunk.astype(np.float64) ** 2))
            self._wake_buf = self._wake_buf[OPENWAKE_FRAME:]
            try:
                result = self._model.predict(chunk)
                if self._detected_key is None:
                    for k in result:
                        self._detected_key = k
                        print(f"[wakeword] Model key: '{k}'", flush=True)
                        break
                score = float(result.get(self._detected_key, 0))
            except Exception:
                score = 0.0

            now = time.monotonic()

            # Primary: full "hey jarvis" detection
            if score > self._threshold:
                if now - self._last_trigger >= self._cooldown:
                    if self._debug:
                        print(f"\n[wakeword] TRIGGERED! score={score:.4f}")
                    self._jarvis_frames = 0
                    self._on_trigger(pcm)
                    return
                continue

            # Secondary: just "jarvis" (without "hey")
            if self._voice_over:
                threshold = self._threshold_jarvis_voiceover
            elif self._music_playing:
                threshold = self._threshold_jarvis_music
            else:
                threshold = self._threshold_jarvis
            if score > threshold:
                self._jarvis_frames += 1
                if self._jarvis_frames >= self._jarvis_min_frames:
                    if now - self._last_trigger >= self._cooldown:
                        if self._debug:
                            print(f"\n[wakeword] JARVIS-ONLY! score={score:.4f}")
                        self._jarvis_frames = 0
                        self._on_trigger(pcm)
                        return
            else:
                self._jarvis_frames = 0

        self._preroll.append(pcm.copy())

    def _on_trigger(self, current_frame: np.ndarray):
        self._state = "RECORDING"
        self._last_trigger = time.monotonic()
        self._start_time = time.monotonic()
        self._speech_started = False
        self._silence_counter = 0
        self._speech_counter = 0
        self._noise_streak = 0
        self._rec_peak_energy = 0.0
        self._jarvis_frames = 0
        self._energy_ring.clear()
        # Reset AEC adaptive filter + reference buffer for clean recording state
        if self._processor:
            self._processor.reset()

        if led_matrix is not None:
            try:
                led_matrix.set_state("recording")
            except Exception:
                pass

        if self._debug:
            print("[wakeword] Recording command...")

        # Small preroll only: enough to catch a fast command onset after the
        # wakeword, without feeding the "hey jarvis" utterance into STT (which
        # the model garbles into junk like "genes", corrupting the command).
        preroll = np.concatenate(list(self._preroll)) if self._preroll else np.array([], dtype=np.int16)
        self._preroll.clear()
        with self._lock:
            self._command_frames = [preroll, current_frame.copy()]

        for cb in self._interrupt_cbs:
            try:
                cb()
            except Exception:
                pass

    def _recording_step(self, pcm: np.ndarray):
        elapsed = time.monotonic() - self._start_time
        if elapsed >= self._max_record_sec:
            if self._debug:
                print(f"\n[wakeword] Max record time reached ({self._max_record_sec}s)")
            self._finish_recording()
            return

        with self._lock:
            self._command_frames.append(pcm.copy())

        energy = float(np.mean(pcm.astype(np.float64) ** 2))
        rms = float(np.sqrt(energy))

        if led_matrix is not None:
            try:
                led_matrix.set_level(rms)
            except Exception:
                pass

        self._energy_ring.append(energy)
        self._rec_peak_energy = max(self._rec_peak_energy, energy)
        rolling_peak = max(self._energy_ring) if self._energy_ring else energy

        # If the peak never exceeds 1.05x baseline, the trigger was pure ambient
        # (noise false-trigger).  Abort early so we don't run to max_record_sec.
        # Deliberately lenient: any real speech exceeds the ambient floor, and
        # the silence-detector below already ends near-silent recordings at 2s.
        if (elapsed >= 2.0
                and self._baseline_energy > 0
                and self._rec_peak_energy < self._baseline_energy * 1.05
                and self._speech_counter >= int(self._min_speech_sec * SAMPLE_RATE / FRAME_SIZE)):
            if self._debug:
                print(f"\n[wakeword] No real speech (peak={self._rec_peak_energy:.0f} "
                      f"< 1.05x baseline={self._baseline_energy:.0f}), aborting")
            with self._lock:
                self._command_frames = []  # discard the noise buffer
            self._finish_recording()
            for cb in self._no_speech_cbs:
                try:
                    cb()
                except Exception:
                    pass
            return

        speech_threshold = rolling_peak * 0.5
        ratio = self._silence_ratio_music if self._music_playing else self._silence_ratio
        silence_threshold = max(
            rolling_peak * ratio,
            self._baseline_energy * 1.3,
        )

        if self._debug:
            sec = int(elapsed)
            if elapsed - sec < 0.04:
                print(f"[wakeword] rec: {elapsed:.1f}s rms={rms:.0f} peak={rolling_peak:.0f} speech={self._speech_started} sil={self._silence_counter}", flush=True)

        min_speech_frames = int(self._min_speech_sec * SAMPLE_RATE / FRAME_SIZE)
        effective_silence = self._silence_sec * 0.6 if self._music_playing else self._silence_sec
        silence_frames = int(effective_silence * SAMPLE_RATE / FRAME_SIZE)

        # When music plays, allow brief noise spikes (residual echo) without
        # fully resetting the silence counter.  Only reset after N consecutive
        # loud frames, so a single beat spike doesn't wipe accumulated silence.
        noise_tolerance = 3 if self._music_playing else 1

        if not self._speech_started:
            if energy > speech_threshold:
                self._speech_started = True
                self._silence_counter = 0
                self._speech_counter = 1
        else:
            if energy > silence_threshold:
                self._noise_streak += 1
                if self._noise_streak >= noise_tolerance:
                    self._silence_counter = 0
                self._speech_counter += 1
            else:
                self._noise_streak = 0
                self._silence_counter += 1
                if (self._speech_counter >= min_speech_frames
                        and self._silence_counter >= silence_frames):
                    if self._debug:
                        print(f"\n[wakeword] Silence detected ({self._silence_sec}s), command done (sc={self._speech_counter} sil={self._silence_counter})")
                    self._finish_recording()

    def _finish_recording(self):
        with self._lock:
            if self._command_frames:
                self._command_audio = np.concatenate(self._command_frames)
            else:
                self._command_audio = np.array([], dtype=np.int16)
            self._command_frames = []
        self._state = "IDLE"
        self._speech_started = False
        self._silence_counter = 0
        self._speech_counter = 0
        self._wake_buf = np.array([], dtype=np.int16)
        if led_matrix is not None:
            try:
                led_matrix.set_state("idle")
            except Exception:
                pass
        # Clear dialogue mode after recording — brain.py will re-enter
        # if another prompt follows
        self._dialogue_mode = False
        self._detected_key = None
        if self._model is not None:
            try:
                self._model.reset()
            except Exception:
                pass
        self._command_ready.set()
