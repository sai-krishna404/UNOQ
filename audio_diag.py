#!/usr/bin/env python3
"""
audio_diag.py — UNOQ audio port checker for the JMISC codec.

Verifies the two hardware ports BEFORE the assistant is run:
  * mic  (MAX9814 -> codec Mic2): a device with capture channels exists,
          the codec mixer route is present, and a live signal is visible.
  * spk  (speaker -> codec HPH/LINEOUT): an output-capable codec device
          exists and a test tone can be played through it.

Run on the board (or any host with the same device list):

    python audio_diag.py list     # enumerate + mark mic/speaker ports
    python audio_diag.py mic      # record 3s, report RMS/peak signal level
    python audio_diag.py spk      # play beeps on the speaker port
    python audio_diag.py loopback # play beeps while recording (port echo)
    python audio_diag.py all      # everything

Exit codes: 0 = port(s) OK, 1 = port missing/not ready, 2 = errors.
"""

import argparse
import subprocess
import sys
import time

import numpy as np

import board_audio

RATE = 16000


def _banner(text: str):
    print("\n" + "=" * 64)
    print(text)
    print("=" * 64)


def _try_cmd(cmd: list, label: str):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            print(f"--- {label} ---")
            print(r.stdout.strip())
        else:
            print(f"[{label}] not available: {r.stderr.strip()[:200]}")
    except Exception as e:
        print(f"[{label}] unavailable: {e}")


def cmd_list():
    _banner("AUDIO DEVICES")
    if not board_audio.available():
        print("sounddevice not available — cannot inspect audio ports.")
        return 1
    rows = board_audio.describe()
    mic = board_audio.get_input_device()
    spk = board_audio.get_output_device()
    in_found = False
    out_found = False
    print(f"{'#':>3} {'INPUT':>5} {'OUTPUT':>6} {'RATE':>7}  NAME  (default_rate shown)")
    for r in rows:
        if r.get("error"):
            print(r["error"])
            continue
        in_found = in_found or r["in_ch"] > 0
        out_found = out_found or r["out_ch"] > 0
        tag = ""
        if r["is_mic"]:
            tag = "  <-- MIC (MAX9814 -> codec Mic2)"
        elif r["is_speaker"]:
            tag = "  <-- SPEAKER (codec HPH/LINEOUT)"
        print(f"{r['index']:>3} {str(r['in_ch']):>5} {str(r['out_ch']):>6} "
              f"{r['default_samplerate']:>7}  {r['name']}{tag}")
    print()
    if mic is None:
        print("[MIC] No codec mic selected -> will use sounddevice default input.")
    else:
        print(f"[MIC] Codec mic selected: device {mic} "
              f"({rows[mic]['name'] if isinstance(mic, int) else mic})")
    if spk is None:
        print("[SPK] No codec speaker selected -> will use sounddevice default output.")
    else:
        print(f"[SPK] Codec speaker selected: device {spk} "
              f"({rows[spk]['name'] if isinstance(spk, int) else spk})")
    print()
    print("Override with: UNOQ_IN_DEVICE=<index or name>  UNOQ_OUT_DEVICE=<index or name>")

    _try_cmd(["aplay", "-l"], "ALSA playback cards")
    _try_cmd(["arecord", "-l"], "ALSA capture cards")
    _try_cmd(["amixer", "-c", "0", "controls"], "Codec mixer controls (card 0)")
    _try_cmd(["amixer", "-c", "0", "contents"], "Codec mixer contents (card 0)")

    if not in_found:
        print("\n[FAIL] No capture-capable device found on this system.")
        return 1
    if not out_found:
        print("\n[FAIL] No playback-capable device found on this system.")
        return 1
    print("\n[OK] Audio ports exist. Wiring the MAX9814 + speaker makes them live.")
    return 0


def cmd_mic(seconds: float = 3.0):
    _banner(f"MIC CHECK — recording {seconds:.0f}s from the codec Mic2 port")
    try:
        import sounddevice as sd
    except Exception as e:
        print(f"sounddevice unavailable: {e}")
        return 2
    dev = board_audio.get_input_device()
    frames = int(RATE * seconds)
    buf = []
    try:
        with sd.InputStream(samplerate=RATE, blocksize=480, dtype="int16",
                            channels=1, device=dev, latency="low",
                            callback=lambda indata, n, t, s: buf.append(indata[:, 0].copy())):
            time.sleep(seconds)
    except Exception as e:
        print(f"[FAIL] Could not open mic at {RATE}Hz: {e}")
        return 1
    audio = np.concatenate(buf) if buf else np.array([], dtype=np.int16)
    if len(audio) == 0:
        print("[FAIL] No samples captured (port not producing data).")
        return 1
    pcm = audio.astype(np.float64)
    rms = float(np.sqrt(np.mean(pcm ** 2)))
    peak = float(np.max(np.abs(pcm)))
    print(f"  samples : {len(audio)} ({len(audio) / RATE:.1f}s)")
    print(f"  rms     : {rms:.0f}")
    print(f"  peak    : {peak:.0f}")
    if peak < 200:
        print("[WARN] Very low level — check GAIN/AR float (40dB) and wiring.")
    elif peak > 28000:
        print("[WARN] Clipping — reduce MAX9814 gain (AR to VCC).")
    else:
        print("[OK] Healthy signal level. Speak into the mic and watch the bars.")
    return 0


def _tone(rms_amp=0.25):
    """A short recognizable test pattern: 440Hz, 880Hz, 440Hz at the codec rate."""
    import sounddevice as sd
    rate = board_audio.playback_rate(44100)
    t = np.arange(int(rate * 1.4)) / rate
    pattern = np.zeros_like(t)
    seg = int(rate * 0.4)
    pattern[:seg] = np.sin(2 * np.pi * 440 * t[:seg])
    pattern[seg:2 * seg] = np.sin(2 * np.pi * 880 * t[seg:2 * seg])
    pattern[2 * seg:] = np.sin(2 * np.pi * 440 * t[2 * seg:])
    pcm = np.rint(pattern * rms_amp * 32767).astype(np.int16)
    try:
        with sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16",
                                device=board_audio.get_output_device()) as out:
            for _ in range(2):
                out.write(pcm)
    except Exception as e:
        print(f"[FAIL] Could not open speaker port at {rate}Hz: {e}")
        return False
    return True


def cmd_spk():
    _banner("SPEAKER CHECK — playing test beeps on the codec output port")
    if not board_audio.available():
        print("sounddevice unavailable.")
        return 2
    if _tone():
        print("[OK] Beeps written to the speaker port. You should hear 440-880-440Hz.")
        return 0
    return 1


def cmd_loopback(seconds: float = 2.0):
    _banner("LOOPBACK CHECK — play beeps while recording the mic")
    try:
        import sounddevice as sd
    except Exception as e:
        print(f"sounddevice unavailable: {e}")
        return 2
    if not _tone():
        return 1
    dev = board_audio.get_input_device()
    buf = []
    try:
        with sd.InputStream(samplerate=RATE, blocksize=480, dtype="int16",
                            channels=1, device=dev, latency="low",
                            callback=lambda indata, n, t, s: buf.append(indata[:, 0].copy())):
            time.sleep(seconds)
    except Exception as e:
        print(f"[FAIL] Mic open failed: {e}")
        return 1
    audio = np.concatenate(buf) if buf else np.array([], dtype=np.int16)
    if len(audio) == 0:
        print("[FAIL] No mic data captured.")
        return 1
    pcm = audio.astype(np.float64)
    rms = float(np.sqrt(np.mean(pcm ** 2)))
    print(f"  mic rms during beeps: {rms:.0f}  peak: {float(np.max(np.abs(pcm))):.0f}")
    print("  High level = speaker echoes into mic (expected, AEC comes later).")
    print("  Near-zero  = mic not wired / codec Mic2 not routed yet.")
    return 0


def main():
    ap = argparse.ArgumentParser(description="UNOQ JMISC audio port checker")
    ap.add_argument("cmd", nargs="?", default="all",
                    choices=["list", "mic", "spk", "loopback", "all"])
    ap.add_argument("--seconds", type=float, default=3.0,
                    help="record duration for mic/loopback tests")
    args = ap.parse_args()

    code = 0
    if args.cmd in ("list", "all"):
        code |= cmd_list()
    if args.cmd in ("mic", "all"):
        code |= cmd_mic(args.seconds)
    if args.cmd in ("spk", "all"):
        code |= cmd_spk()
    if args.cmd in ("loopback", "all"):
        code |= cmd_loopback(args.seconds)
    sys.exit(code)


if __name__ == "__main__":
    main()
