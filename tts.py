"""
tts.py — JARVIS-style TTS. Uses the on-board sherpa engine with piper fallback.
Optimized: pre-caches common phrases, fast synthesis settings.
"""

import os
import queue
import random
import shutil
import subprocess
import threading
import time
import urllib.request
import tempfile
import hashlib
import wave
import numpy as np

import board_audio
import board_output

VOICE_NAME = "en_GB-alan-low"
MODEL_DIR = os.path.expanduser("~/.unoq/piper")
MODEL_URL = (
    f"https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_GB/"
    f"alan/low/en_GB-alan-low.onnx"
)
CONFIG_URL = MODEL_URL + ".json"
BIN_DIR = os.path.join(MODEL_DIR, "bin")
_model_path = os.path.join(MODEL_DIR, f"{VOICE_NAME}.onnx")
_config_path = os.path.join(MODEL_DIR, f"{VOICE_NAME}.onnx.json")

# TTS cache for pre-generated phrases
TTS_CACHE_DIR = os.path.expanduser("~/.unoq/tts_cache")

PHRASES = {
    "playing": [
        "Playing {song}, sir.",
        "Now playing {song}.",
        "{song}, as requested.",
        "I have located {song}. Playing it now.",
        "{song}, coming through the speakers.",
    ],
    "welcome": [
        "Good day, sir. UNOQ is ready for your command.",
        "At your service, sir. How may I assist you?",
        "System online. Awaiting your instructions.",
    ],
    "goodbye": [
        "Shutting down. Goodbye, sir.",
        "Until next time, sir.",
        "Powering down. Do call when you need me.",
    ],
}

_q: queue.Queue = queue.Queue()
_worker_started = False
_counter = 0
_counter_lock = threading.Lock()
_current_proc: subprocess.Popen | None = None
_proc_lock = threading.Lock()
_sd_until = 0.0
_sd_lock = threading.Lock()

# Pre-generated phrase cache
_tts_cache: dict[str, str] = {}
_tts_cache_lock = threading.Lock()

# Sherpa in-process TTS (same en_GB-alan-low voice; streams chunks, no per-call
# model load like the piper subprocess). Loaded once in the background.
SHERPA_MODEL_DIR = os.environ.get(
    "UNOQ_TTS_MODEL_DIR",
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "tts_models",
        "vits-piper-en_GB-alan-low",
    ),
)
SHERPA_MODEL_ONNX = os.path.join(SHERPA_MODEL_DIR, "en_GB-alan-low.onnx")

_sherpa_tts = None
_sherpa_lock = threading.Lock()
_sherpa_ready = threading.Event()
_sherpa_gen_lock = threading.Lock()


def _load_sherpa_tts():
    global _sherpa_tts
    try:
        import sherpa_onnx
    except Exception:
        return
    if not os.path.exists(SHERPA_MODEL_ONNX):
        return
    try:
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=SHERPA_MODEL_ONNX,
                    data_dir=os.path.join(SHERPA_MODEL_DIR, "espeak-ng-data"),
                    tokens=os.path.join(SHERPA_MODEL_DIR, "tokens.txt"),
                ),
                num_threads=1,
                debug=False,
            ),
            max_num_sentences=2147483647,
        )
        with _sherpa_lock:
            _sherpa_tts = sherpa_onnx.OfflineTts(config)
        print("[tts] Sherpa TTS engine ready")
    except Exception as e:
        print(f"[tts] Sherpa TTS init failed: {e}")
    finally:
        _sherpa_ready.set()


def _get_sherpa_tts():
    with _sherpa_lock:
        return _sherpa_tts


threading.Thread(target=_load_sherpa_tts, daemon=True).start()


def _download(url: str, dest: str):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"Downloading {url.split('/')[-1]}...")
    urllib.request.urlretrieve(url, dest)
    print("Done.")


def _ensure_model():
    if os.path.exists(_model_path) and os.path.exists(_config_path):
        return
    print("Setting up Piper TTS voice...")
    _download(MODEL_URL, _model_path)
    _download(CONFIG_URL, _config_path)


def _ensure_piper():
    bin_path = os.path.join(BIN_DIR, "piper")
    if os.path.exists(bin_path) and os.access(bin_path, os.X_OK):
        return
    if shutil.which("piper"):
        return

    print("Piper binary not found. Downloading...")
    os.makedirs(BIN_DIR, exist_ok=True)

    import platform as _plat
    arch = _plat.machine()
    if arch == "aarch64":
        asset = "piper_linux_aarch64.tar.gz"
    elif arch == "armv7l":
        asset = "piper_linux_armv7l.tar.gz"
    else:
        asset = "piper_linux_x86_64.tar.gz"

    url = f"https://github.com/rhasspy/piper/releases/latest/download/{asset}"
    tarball = os.path.join(BIN_DIR, asset)
    _download(url, tarball)

    import tarfile
    extract_dir = os.path.join(BIN_DIR, "_extract")
    shutil.rmtree(extract_dir, ignore_errors=True)
    os.makedirs(extract_dir, exist_ok=True)
    with tarfile.open(tarball) as f:
        f.extractall(extract_dir)
    os.unlink(tarball)

    src = os.path.join(extract_dir, "piper")
    if os.path.isdir(src):
        for item in os.listdir(src):
            s = os.path.join(src, item)
            d = os.path.join(BIN_DIR, item)
            if os.path.isdir(s):
                shutil.copytree(s, d, dirs_exist_ok=True)
            else:
                shutil.copy2(s, d)
            if item == "piper":
                os.chmod(d, 0o755)
    shutil.rmtree(extract_dir, ignore_errors=True)


def _get_cache_path(text: str) -> str:
    """Get cache file path for text."""
    os.makedirs(TTS_CACHE_DIR, exist_ok=True)
    hash_key = hashlib.md5(text.encode()).hexdigest()[:16]
    return os.path.join(TTS_CACHE_DIR, f"{hash_key}.wav")


def _pregenerate_common_phrases():
    """Pre-generate common phrases at startup (background)."""
    phrases_to_cache = []
    
    # Add all template phrases with common substitutions
    for category, templates in PHRASES.items():
        for template in templates:
            if "{song}" in template:
                # Common song names for cache warming
                for song in ["your song", "the track", "music"]:
                    phrases_to_cache.append(template.format(song=song))
            else:
                phrases_to_cache.append(template)
    
    # Add common answers
    common_answers = [
        "I don't know.",
        "Let me check.",
        "Here is what I found.",
        "The answer is unknown.",
        "Yes, sir.",
        "No, sir.",
        "Understood.",
    ]
    phrases_to_cache.extend(common_answers)
    
    # Generate in background
    def generate():
        # With the sherpa engine, TTS streams on demand (~2s) and caches on
        # first use, so pre-warming is unnecessary — and would contend on the
        # generation lock with live speech. Only pre-warm for piper.
        if _get_sherpa_tts() is None:
            _sherpa_ready.wait(timeout=20)
        if _get_sherpa_tts() is not None:
            return
        for phrase in phrases_to_cache:
            _generate_cached(phrase)

    threading.Thread(target=generate, daemon=True).start()


def _sherpa_generate_wav(text: str, wav_path: str) -> bool:
    """Synthesize text with the sherpa engine into a wav file. Returns True on
    success. Callers must hold _sherpa_gen_lock."""
    tts = _get_sherpa_tts()
    if tts is None:
        return False
    tmp_path = wav_path + ".tmp"
    wf = None
    try:
        wf = wave.open(tmp_path, "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(tts.sample_rate)

        def _cb(samples, sample_rate):
            pcm = np.clip(np.asarray(samples, dtype=np.float32) * 32767.0,
                          -32768, 32767).astype(np.int16)
            wf.writeframes(pcm.tobytes())
            return 0

        with _sherpa_gen_lock:
            tts.generate(text, callback=_cb)
        wf.close()
        wf = None
        os.replace(tmp_path, wav_path)
        return True
    except Exception:
        return False
    finally:
        if wf is not None:
            try:
                wf.close()
            except Exception:
                pass
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


def _generate_cached(text: str) -> str:
    """Generate and cache audio for text (sherpa if ready, else piper)."""
    cache_path = _get_cache_path(text)
    if os.path.exists(cache_path):
        with _tts_cache_lock:
            _tts_cache[text] = cache_path
        return cache_path
    if _get_sherpa_tts() is not None and _sherpa_generate_wav(text, cache_path):
        with _tts_cache_lock:
            _tts_cache[text] = cache_path
        return cache_path
    return _generate_piper_cached(text)


def _stream_sherpa(text: str) -> bool:
    """Synthesize with the sherpa engine, streaming each chunk to the active
    sink while caching the full wav. Returns True if audio reached a sink."""
    global _sd_until
    tts = _get_sherpa_tts()
    if tts is None:
        return False

    cache_path = _get_cache_path(text)
    tmp_path = cache_path + ".tmp"
    played = [False]
    stream = None
    wf = None
    try:
        wf = wave.open(tmp_path, "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(tts.sample_rate)
        play_rate = board_output.playback_rate(tts.sample_rate)
        stream = board_output.get_output_stream(play_rate, channels=1)
        stream.start()

        def _cb(samples, sample_rate):
            pcm = np.clip(np.asarray(samples, dtype=np.float32) * 32767.0,
                          -32768, 32767).astype(np.int16)
            wf.writeframes(pcm.tobytes())
            if play_rate != tts.sample_rate:
                pcm = board_audio.resample_pcm(pcm, tts.sample_rate, play_rate)
            try:
                stream.write(pcm.tobytes())
                with _sd_lock:
                    _sd_until = time.monotonic() + 0.35
                played[0] = True
            except Exception:
                pass
            return 0

        with _sherpa_gen_lock:
            tts.generate(text, callback=_cb)
        stream.close()
        stream = None
        wf.close()
        wf = None
        with _sd_lock:
            _sd_until = time.monotonic() + 0.3
        os.replace(tmp_path, cache_path)
        with _tts_cache_lock:
            _tts_cache[text] = cache_path
        return played[0]
    except Exception:
        return False
    finally:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
        if wf is not None:
            try:
                wf.close()
            except Exception:
                pass
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


def _generate_piper_cached(text: str) -> str:
    """Generate and cache Piper audio, return cached file path."""
    cache_path = _get_cache_path(text)
    if os.path.exists(cache_path):
        return cache_path
    
    _ensure_model()
    bin_path = os.path.join(BIN_DIR, "piper")
    if not os.path.exists(bin_path):
        bin_path = shutil.which("piper")
    if not bin_path:
        return ""
    
    try:
        tmp_path = cache_path + ".tmp"
        subprocess.run(
            [bin_path, "--model", _model_path, "--output-file", tmp_path],
            input=text.encode("utf-8"),
            capture_output=True,
        )
        if os.path.exists(tmp_path):
            os.replace(tmp_path, cache_path)
            with _tts_cache_lock:
                _tts_cache[text] = cache_path
            return cache_path
    except Exception:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
    return ""


def _push_wav_aec_ref(wav_path: str):
    """Read wav file and push PCM as AEC reference in background thread."""
    try:
        from audio_processing import get_audio_processor
        proc = get_audio_processor()
        if not proc or not proc.enabled:
            return

        with wave.open(wav_path, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        if sampwidth == 2:
            pcm = np.frombuffer(raw, dtype=np.int16)
        elif sampwidth == 4:
            pcm = np.frombuffer(raw, dtype=np.int32).astype(np.int16)
        else:
            return

        if n_channels > 1:
            pcm = pcm[::n_channels]

        chunk_size = 480
        offset = 0
        while offset < len(pcm):
            chunk = pcm[offset:offset + chunk_size]
            if len(chunk) == 0:
                break
            if len(chunk) < chunk_size:
                chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
            proc.push_reference(chunk)
            offset += chunk_size
            time.sleep(0.01)
    except Exception:
        pass


def _play_wav_sd(wav_path: str) -> bool:
    """Stream a WAV through the codec output at its native sample rate.
    Returns True if the audio was handed to a playback sink."""
    global _sd_until
    try:
        with wave.open(wav_path, "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            frames = wf.readframes(wf.getnframes())
            duration = wf.getnframes() / float(rate) if rate else 0.0
        play_rate = board_output.playback_rate(rate)
        if play_rate != rate:
            pcm = np.frombuffer(frames, dtype=np.int16)
            if channels > 1:
                pcm = pcm.reshape(-1, channels)
            pcm = board_audio.resample_pcm(pcm, rate, play_rate)
            frames = pcm.tobytes()
        with _sd_lock:
            _sd_until = time.monotonic() + 0.3
        stream = board_output.get_output_stream(play_rate, channels=channels)
        try:
            stream.start()
            stream.write(frames)
            return True
        finally:
            stream.close()
    except Exception:
        return False


def _speak_piper_cached(text: str):
    """Speak using cached Piper audio if available."""
    global _current_proc
    with _tts_cache_lock:
        cache_path = _tts_cache.get(text) or _get_cache_path(text)

    if os.path.exists(cache_path):
        wav_path = cache_path
        with _tts_cache_lock:
            _tts_cache[text] = cache_path
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = f.name

        _ensure_model()
        bin_path = os.path.join(BIN_DIR, "piper")
        if not os.path.exists(bin_path):
            bin_path = shutil.which("piper")
        if not bin_path:
            return

        try:
            subprocess.run(
                [bin_path, "--model", _model_path, "--output-file", wav_path],
                input=text.encode("utf-8"),
                capture_output=True,
            )
        except Exception:
            if os.path.exists(wav_path):
                os.unlink(wav_path)
            return

    ref_thread = threading.Thread(target=_push_wav_aec_ref, args=(wav_path,), daemon=True)
    ref_thread.start()

    try:
        if _play_wav_sd(wav_path):
            return
        try:
            subprocess.run(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", wav_path],
                timeout=30,
            )
        except Exception:
            with _proc_lock:
                _current_proc = subprocess.Popen(
                    ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", wav_path],
                )
            _current_proc.wait()
            with _proc_lock:
                _current_proc = None
    except Exception:
        pass
    finally:
        if wav_path not in _tts_cache.values() and os.path.exists(wav_path):
            os.unlink(wav_path)


def _speak(text: str):
    _ensure_piper()

    # Linux — sherpa in-process engine first (streaming, cache built on the
    # fly); fall back to the piper subprocess if unavailable or sink failed.
    if _get_sherpa_tts() is not None:
        if _stream_sherpa(text):
            return
        # No sink: cache was still built, piper path replays it via ffplay.
    bin_path = os.path.join(BIN_DIR, "piper")
    if os.path.exists(bin_path) or shutil.which("piper"):
        _speak_piper_cached(text)
    else:
        pass


def _worker():
    global _counter
    while True:
        text = _q.get()
        if text is None:
            break
        try:
            _speak(text)
        except Exception:
            import traceback
            traceback.print_exc()
        finally:
            with _counter_lock:
                if _counter > 0:
                    _counter -= 1


def _enqueue(text: str):
    global _worker_started, _counter
    with _counter_lock:
        _counter += 1
    if not _worker_started:
        _worker_started = True
        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        # Start cache warming after worker starts
        _pregenerate_common_phrases()
    _q.put(text)


def _pick(msgs: list[str], **kw):
    msg = random.choice(msgs)
    for k, v in kw.items():
        msg = msg.replace("{" + k + "}", v)
    return msg


def wait_until_done(timeout: float = 30.0):
    t0 = time.monotonic()
    while True:
        with _counter_lock:
            if _counter == 0:
                break
        if time.monotonic() - t0 > timeout:
            break
        time.sleep(0.1)
    time.sleep(0.2)


def is_speaking() -> bool:
    """True while TTS audio is still queued or playing."""
    with _counter_lock:
        if _counter > 0:
            return True
    with _proc_lock:
        if _current_proc is not None:
            return True
    with _sd_lock:
        return time.monotonic() < _sd_until


def stop():
    global _counter, _current_proc, _sd_until
    with _sd_lock:
        _sd_until = 0.0
    with _proc_lock:
        if _current_proc:
            _current_proc.terminate()
            _current_proc = None
    while not _q.empty():
        try:
            _q.get_nowait()
        except queue.Empty:
            break
    with _counter_lock:
        _counter = 0
    with _proc_lock:
        _current_proc = None


def say_playing(song: str):
    msg = _pick(PHRASES["playing"], song=song)
    _enqueue(msg)


def say_answer(answer: str):
    first = answer.strip().split("\n")[0].rstrip(".")
    _enqueue(first)


def say(text: str):
    _enqueue(text)


def say_welcome():
    msg = _pick(PHRASES["welcome"])
    _enqueue(msg)


def say_goodbye():
    msg = _pick(PHRASES["goodbye"])
    _enqueue(msg)