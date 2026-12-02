"""
led_matrix.py — drive the UNO Q 8x13 LED matrix from Python.

The MCU runs the led-matrix-painter sketch, which exposes a `draw` RPC
(via Arduino_RouterBridge). This module talks msgpackrpc directly to the
router socket (/var/run/arduino-router.sock), so no `arduino` python package
is required.

Matrix layout: 13 wide x 8 tall, row-major. Each of the 104 values is a
3-bit grayscale pixel (0..7).

States: idle, recording, processing, speaking. A background thread renders
the current state at ~25 fps. The recording state shows a live level meter;
speaking auto-activates when a `speaking_fn` callback returns True.
"""

import os
import time
import math
import threading

try:
    import msgpack
except ImportError:
    msgpack = None

SOCKET_PATH = "/var/run/arduino-router.sock"
WIDTH = 13
HEIGHT = 8
_FRAME_SIZE = WIDTH * HEIGHT  # 104

_LEVEL_MAX = 5000.0  # rms scale for the level meter (full-ish speech)
_lock = threading.Lock()
_state = "idle"
_level = 0.0
_speaking_fn = None
_sock = None
_sock_lock = threading.Lock()
_thread = None
_running = False
_last_ok = False


def _blank() -> bytearray:
    return bytearray(_FRAME_SIZE)


def _set(px, row, col, val):
    px[row * WIDTH + col] = max(0, min(7, int(val)))


def _draw_circle(px, cx, cy, radius, val, thickness=1.0):
    for row in range(HEIGHT):
        for col in range(WIDTH):
            d = math.hypot(col - cx, row - cy)
            if abs(d - radius) <= thickness:
                _set(px, row, col, val)


def _fill_bar(px, col, height, val):
    h = int(round(height))
    for row in range(HEIGHT - 1, HEIGHT - 1 - h, -1):
        if row < 0:
            break
        _set(px, row, col, val)


def _frame_idle(t: float) -> bytes:
    px = _blank()
    # breathing center square
    b = 2 + 5 * (0.5 + 0.5 * math.sin(t / 1.0))
    for row in (2, 3, 4, 5):
        for col in (5, 6, 7, 8):
            _set(px, row, col, b)
    return bytes(px)


def _frame_recording(t: float, level: float) -> bytes:
    px = _blank()
    # equalizer bars driven by live level
    lvl = max(0.0, min(1.0, level))
    amp = [0.4, 0.7, 1.0, 0.8, 0.6, 1.0, 0.7, 0.5, 0.9, 1.0, 0.8, 0.6, 0.4]
    for col, a in enumerate(amp):
        h = max(0.2, min(HEIGHT, 0.3 + lvl * (HEIGHT - 0.5) * a))
        val = 7 if lvl > 0.5 else 4
        _fill_bar(px, col, h, val)
    # top scan line
    row = (int(t / 0.12) % (HEIGHT - 1))
    for col in range(WIDTH):
        _set(px, row, col, min(7, _px_val(px, row, col) + 2))
    return bytes(px)


def _px_val(px, row, col):
    return px[row * WIDTH + col]


def _frame_processing(t: float) -> bytes:
    px = _blank()
    # rotating arc (spinner) around center
    cx, cy = 6.0, 3.5
    radius = 4.0
    angle = (t / 0.6) * 2 * math.pi
    for k in range(5):
        a = angle - k * 0.5
        col = cx + radius * math.cos(a)
        row = cy + radius * math.sin(a)
        _set(px, int(round(row)), int(round(col)), 7 - k)
    return bytes(px)


def _frame_speaking(t: float, level: float) -> bytes:
    px = _blank()
    # bouncing bars
    lvl = max(0.2, min(1.0, level))
    for col in range(WIDTH):
        phase = col * 0.9
        wave = 0.5 + 0.5 * math.sin(t / 0.25 + phase)
        h = 0.5 + lvl * (HEIGHT - 1.0) * wave
        _fill_bar(px, col, h, 5 + col % 3)
    return bytes(px)


def _render_frame() -> bytes:
    global _state, _level, _speaking_fn
    t = time.monotonic()
    with _lock:
        state = _state
        level = _level
        speaking_fn = _speaking_fn
    try:
        if speaking_fn is not None and speaking_fn():
            state = "speaking"
    except Exception:
        pass
    if state == "recording":
        return _frame_recording(t, level)
    if state == "processing":
        return _frame_processing(t)
    if state == "speaking":
        return _frame_speaking(t, level)
    return _frame_idle(t)


def _connect() -> bool:
    global _sock
    if msgpack is None:
        return False
    try:
        s = _sock
        if s is not None:
            return True
        s = socket_sock()
        if s is None:
            return False
        _sock = s
        return True
    except Exception:
        return False


def socket_sock():
    import socket
    if not os.path.exists(SOCKET_PATH):
        return None
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(2.0)
    s.connect(SOCKET_PATH)
    return s


def _draw(frame: bytes) -> bool:
    """Send one 104-byte frame via the router's `draw` RPC."""
    global _sock
    if msgpack is None:
        return False
    with _sock_lock:
        try:
            if _sock is None and not _connect():
                return False
            _sock.sendall(msgpack.packb([0, 1, "draw", [frame]]))
            _sock.recv(65536)
            return True
        except Exception:
            try:
                if _sock is not None:
                    _sock.close()
            except Exception:
                pass
            _sock = None
            return False


def _worker():
    global _running, _last_ok
    last_error_log = 0.0
    draw_count = 0
    ok_count = 0
    t0 = time.monotonic()
    while _running:
        try:
            frame = _render_frame()
            ok = _draw(frame)
            _last_ok = ok
            draw_count += 1
            if ok:
                ok_count += 1
            if not ok and time.monotonic() - last_error_log > 5.0:
                print("[led_matrix] router draw failed (MCU/router offline?)", flush=True)
                last_error_log = time.monotonic()
        except Exception as e:
            if time.monotonic() - last_error_log > 5.0:
                print(f"[led_matrix] error: {e}", flush=True)
                last_error_log = time.monotonic()
        if draw_count % 125 == 0:
            print(f"[led_matrix] draw heartbeat: {ok_count}/{draw_count} ok", flush=True)
        time.sleep(1.0 / 25.0)


def start():
    global _thread, _running
    with _lock:
        if _thread is not None and _thread.is_alive():
            return
        _running = True
    print("[led_matrix] starting render thread", flush=True)
    _thread = threading.Thread(target=_worker, daemon=True)
    _thread.start()


def stop():
    global _running
    with _lock:
        _running = False


def set_state(state: str):
    global _state
    valid = {"idle", "recording", "processing", "speaking"}
    if state not in valid:
        return
    with _lock:
        _state = state


def set_level(rms: float):
    global _level
    with _lock:
        _level = rms / _LEVEL_MAX if rms >= 0 else 0.0


def set_speaking_source(fn):
    global _speaking_fn
    with _lock:
        _speaking_fn = fn


def available() -> bool:
    return os.path.exists(SOCKET_PATH)
