import argparse
import json
import socket
import threading
import time

import numpy as np
import sounddevice as sd

PLAYBACK_PORT = 8902


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def _resample(x, from_rate, to_rate):
    if from_rate == to_rate:
        return x
    if x.size == 0:
        return x
    if from_rate > to_rate and from_rate % to_rate == 0:
        ratio = from_rate // to_rate
        n = (x.shape[0] // ratio) * ratio
        if n == 0:
            return np.empty((0, *x.shape[1:]), dtype=np.float64)
        y = x[:n].reshape(-1, ratio, *x.shape[1:]).astype(np.float64)
        return y.mean(axis=1)
    if to_rate > from_rate and to_rate % from_rate == 0:
        ratio = to_rate // from_rate
        return np.repeat(x.astype(np.float64), ratio, axis=0)
    g = _gcd(from_rate, to_rate)
    up, down = to_rate // g, from_rate // g
    from scipy.signal import resample_poly
    return resample_poly(x.astype(np.float64), up, down, axis=0)


def _read_line(sock):
    buf = b""
    while not buf.endswith(b"\n"):
        c = sock.recv(1)
        if not c:
            return None
        buf += c
    return buf


def _default_device():
    try:
        idx = sd.default.device[1]
    except Exception:
        idx = None
    if idx is None:
        devices = sd.query_devices()
        for i, d in enumerate(devices):
            if d.get("max_output_channels", 0) > 0:
                idx = i
                break
    if idx is None:
        raise RuntimeError("no default audio device found")
    return idx


def playback_thread(port, stop_event, verbose):
    out = None
    out_idx = None
    out_rate = None
    while not stop_event.is_set():
        try:
            sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        except OSError:
            time.sleep(1)
            continue
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            line = _read_line(sock)
            if not line:
                sock.close()
                continue
            hs = json.loads(line)
            if hs.get("type") != "output":
                sock.close()
                continue
            sock.settimeout(None)
            rate = int(hs["rate"])
            channels = int(hs["channels"])
            if verbose:
                print(f"[playback] board sending {rate}Hz x{channels} {hs.get('dtype','int16')}")
            if out_idx is None:
                out_idx = _default_device()
            if out_rate is None:
                out_rate = int(sd.query_devices(out_idx)["default_samplerate"])
            if out is None:
                out = sd.RawOutputStream(samplerate=out_rate, channels=channels,
                                         dtype="int16", blocksize=0,
                                         latency="low")
                out.start()
                if verbose:
                    print(f"[playback] playing {rate}Hz x{channels} on device {out_idx} @ {out_rate}Hz")
            target_frames = max(256, out_rate // 10)
            buf = np.empty((0, channels), dtype=np.int16)
            while not stop_event.is_set():
                chunk = sock.recv(65536)
                if not chunk:
                    break
                pcm = np.frombuffer(chunk, dtype=np.int16).reshape(-1, channels)
                buf = np.concatenate([buf, pcm])
                while len(buf) >= target_frames:
                    frames = buf[:target_frames]
                    buf = buf[target_frames:]
                    if rate == out_rate:
                        send = frames
                    else:
                        resampled = _resample(frames.astype(np.float64), rate, out_rate)
                        send = np.rint(resampled).astype(np.int16)
                    out.write(np.ascontiguousarray(send).tobytes())
        except Exception as e:
            if verbose:
                print(f"[playback] error: {e}")
        finally:
            try:
                sock.close()
            except Exception:
                pass
        if verbose:
            print("[playback] disconnected, reconnecting...")


def main():
    ap = argparse.ArgumentParser(description="Mac speaker bridge for on-board UNOQ")
    ap.add_argument("--spk-port", type=int, default=PLAYBACK_PORT)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    stop_event = threading.Event()
    t = threading.Thread(target=playback_thread, args=(args.spk_port, stop_event, args.verbose), daemon=True)
    t.start()
    print(f"Mac speaker bridge running. Board mic stays local; output streams over "
          f"'adb forward tcp:{args.spk_port} tcp:{args.spk_port}'.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        stop_event.set()


if __name__ == "__main__":
    main()
