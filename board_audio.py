"""
board_audio.py — Resolve the on-board codec (JMISC) audio devices for UNO Q.

The MAX9814 mic lands on the codec's Mic2 input and the speaker hangs off the
codec's headphone/line output. Both appear as ALSA/sounddevice PCM devices on
the QRB2210. Exact card/subdevice names vary with the kernel and the active
audio stack, so selection is:

    1. env override        UNOQ_IN_DEVICE / UNOQ_OUT_DEVICE (index or name
                           substring; name wins over index when both match)
    2. codec-card name scan (ArduinoAudio / wc-codec / codec / mic ...)
    3. first suitable device (output only; avoids loopback/USB/HDMI)
    4. system default      -> None (let sounddevice pick the default)

Playback helpers also expose the codec's NATIVE sample rate and a resampler,
so TTS (22.05k) and music (44.1k) can be played without PortAudio rejecting
the rate on hardware that only accepts 48k/16k.
"""

import os
import math
import threading

import numpy as np

try:
    import sounddevice as sd
except Exception:
    sd = None

# Names that must point at the on-board codec, never at USB/HDMI/BT mics.
_INPUT_TOKENS = (
    "arduinoaudio", "wc-codec", "wcd", "codec",
    "mic", "capture", "analog", "qrb", "pdm",
)
_OUTPUT_TOKENS = (
    "arduinoaudio", "wc-codec", "wcd", "codec",
    "speaker", "headphone", "hph", "lineout", "analog", "qrb",
)
_AVOID_TOKENS = (
    "loopback", "loop", "bluetooth", "bluez", "usb",
    "spdif", "hdmi", "front", "rear", "iec958",
)

_lock = threading.Lock()
_cache = {"in": None, "out": None, "in_set": False, "out_set": False}


def available() -> bool:
    return sd is not None


def _device_name(dev) -> str:
    return str(dev.get("name", "")).lower()


def _is_avoided(dev) -> bool:
    name = _device_name(dev)
    return any(tok in name for tok in _AVOID_TOKENS)


def _score(name: str, tokens) -> int:
    if not name:
        return 0
    score = 0
    for tok in tokens:
        if tok in name:
            score += 10 - min(5, len(tok))  # more specific token wins
    return score


def _env_selector(env_key: str):
    raw = os.environ.get(env_key, "").strip()
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)
    return raw


def _pick(devices, env_key: str, tokens) -> object:
    """Pick a device selector (int index or name substring) or None."""
    sel = _env_selector(env_key)
    if sel is not None:
        if isinstance(sel, int):
            if 0 <= sel < len(devices):
                return sel
        else:
            needle = sel.lower()
            for i, dev in enumerate(devices):
                if needle in _device_name(dev):
                    return i
            # Non-numeric, non-matching env value -> fall through to scan
    best_idx = None
    best_score = 0
    for i, dev in enumerate(devices):
        name = _device_name(dev)
        if _is_avoided(dev):
            continue
        score = _score(name, tokens)
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx


def get_input_device() -> object:
    """Sounddevice selector for the codec mic input, or None for default."""
    if sd is None:
        return None
    with _lock:
        if _cache["in_set"]:
            return _cache["in"]
        dev = _pick(sd.query_devices(), "UNOQ_IN_DEVICE", _INPUT_TOKENS)
        _cache["in"], _cache["in_set"] = dev, True
        return dev


def get_output_device() -> object:
    """Sounddevice selector for the codec speaker output, or None for default."""
    if sd is None:
        return None
    with _lock:
        if _cache["out_set"]:
            return _cache["out"]
        devices = sd.query_devices()
        dev = _pick(devices, "UNOQ_OUT_DEVICE", _OUTPUT_TOKENS)
        if dev is None:
            # Last resort: first non-avoided output-capable device (keeps the
            # codec path even if the ALSA card names are unexpected).
            for i, d in enumerate(devices):
                if _is_avoided(d):
                    continue
                if d.get("max_output_channels", 0) > 0:
                    dev = i
                    break
        _cache["out"], _cache["out_set"] = dev, True
        return dev


def output_samplerate() -> int:
    """Native default sample rate of the output device, or 0 if unknown.

    Honors UNOQ_OUT_SAMPLERATE override (the UNO Q codec reports 44100 to
    PortAudio but only reliably plays back at 48000).
    """
    env = os.environ.get("UNOQ_OUT_SAMPLERATE", "").strip()
    if env.isdigit():
        return int(env)
    if sd is None:
        return 0
    dev = get_output_device()
    if dev is None:
        return 0
    try:
        info = sd.query_devices(dev)
        return int(info.get("default_samplerate", 0) or 0)
    except Exception:
        return 0


def playback_rate(requested: int) -> int:
    """Effective playback rate: codec native rate if known, else requested."""
    native = output_samplerate()
    return native if native > 0 else int(requested)


def resample_pcm(pcm: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Resample int16 PCM (1-D or 2-D, axis 0 = samples) to a target rate.

    Uses exact decimation/interpolation for integer ratios and a polyphase
    resampler otherwise. Returns a copy at the target rate.
    """
    arr = np.asarray(pcm, dtype=np.int16)
    if arr.size == 0 or from_rate == to_rate:
        return arr
    if arr.ndim == 1:
        arr = arr[:, None]

    n = arr.shape[0]
    if from_rate > to_rate and from_rate % to_rate == 0:
        ratio = from_rate // to_rate
        usable = (n // ratio) * ratio
        if usable == 0:
            return np.empty((0, arr.shape[1]), dtype=np.int16)
        out = arr[:usable].reshape(-1, ratio, arr.shape[1]).mean(axis=1)
        return np.rint(out).astype(np.int16)
    if to_rate > from_rate and to_rate % from_rate == 0:
        ratio = to_rate // from_rate
        return np.repeat(arr, ratio, axis=0)

    from scipy.signal import resample_poly
    g = math.gcd(from_rate, to_rate)
    up, down = to_rate // g, from_rate // g
    out = resample_poly(arr.astype(np.float64), up, down, axis=0)
    return np.clip(np.rint(out), -32768, 32767).astype(np.int16)


def describe() -> list:
    """Human-readable device report (used by audio_diag.py)."""
    if sd is None:
        return [{"error": "sounddevice not available"}]
    rows = []
    in_dev = get_input_device()
    out_dev = get_output_device()
    for i, d in enumerate(sd.query_devices()):
        rows.append({
            "index": i,
            "name": d.get("name", ""),
            "hostapi": d.get("hostapi", 0),
            "in_ch": d.get("max_input_channels", 0),
            "out_ch": d.get("max_output_channels", 0),
            "default_samplerate": d.get("default_samplerate", 0),
            "is_mic": in_dev == i,
            "is_speaker": out_dev == i,
        })
    return rows
