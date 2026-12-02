"""
board_output.py — unified playback output for UNO Q.

Routes playback to either:
  * the on-board codec (sounddevice) — normal mode, or
  * the Mac audio bridge over adb-forwarded TCP (UNOQ_OUTPUT_MAC=1) — used for
    testing through the Mac's speakers until a real speaker is wired to the
    board. The board mic stays local (board_mic.py) in both modes.

get_output_stream() returns an object with the sd.RawOutputStream contract
(start/write/stop/close); playback_rate() returns the sample rate the caller
must hand that stream (the Mac bridge resamples to the Mac device rate, so in
bridge mode the board sends the native rate and the Mac resamples).
"""

import json
import os
import socket
import threading
import time

import numpy as np

import board_audio

PLAYBACK_PORT = 8902


def use_mac_output() -> bool:
    return os.environ.get("UNOQ_OUTPUT_MAC") == "1"


def playback_rate(requested: int) -> int:
    """Rate to feed the output sink. In bridge mode the Mac resamples, so the
    board sends the native rate and skips its own resample."""
    if use_mac_output():
        return int(requested)
    return board_audio.playback_rate(requested)


def get_output_stream(samplerate, channels, blocksize=0):
    """Return a stream with the sd.RawOutputStream contract for the active mode."""
    if use_mac_output():
        return RemoteRawOutputStream(samplerate=samplerate, channels=channels,
                                     blocksize=blocksize)
    import sounddevice as sd
    return sd.RawOutputStream(
        samplerate=samplerate,
        blocksize=blocksize,
        dtype="int16",
        channels=channels,
        latency="low",
        device=board_audio.get_output_device(),
    )


def _sock_listen(port):
    last_err = None
    for _ in range(30):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            s.listen(2)
            return s
        except OSError as e:
            last_err = e
            try:
                s.close()
            except Exception:
                pass
            time.sleep(0.1)
    raise last_err if last_err is not None else RuntimeError(f"cannot bind {port}")


class RemoteRawOutputStream:
    """RawOutputStream-compatible sink that streams PCM to the Mac audio bridge.

    Listens on PLAYBACK_PORT; the Mac bridge connects through 'adb forward
    tcp:PLAYBACK_PORT tcp:PLAYBACK_PORT'. Until a bridge connects, write() blocks
    briefly and then drops the audio (board stays responsive without speakers).
    """

    def __init__(self, samplerate, blocksize=0, dtype="int16", channels=1,
                 latency=None, **kwargs):
        self.samplerate = int(samplerate)
        self.blocksize = int(blocksize)
        self.dtype = dtype
        self.channels = int(channels)
        self._listener = _sock_listen(PLAYBACK_PORT)
        self._conn = None
        self._conn_lock = threading.Lock()
        self._ready = threading.Event()
        self._send_lock = threading.Lock()
        self._closed = threading.Event()
        self._serving = threading.Thread(target=self._serve, daemon=True)

    def start(self):
        if not self._serving.is_alive():
            self._serving.start()

    def _serve(self):
        while not self._closed.is_set():
            try:
                self._listener.settimeout(0.5)
                conn, _ = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                handshake = json.dumps({
                    "type": "output",
                    "rate": self.samplerate,
                    "channels": self.channels,
                    "dtype": self.dtype,
                })
                with self._send_lock:
                    conn.sendall(handshake.encode() + b"\n")
            except OSError:
                try:
                    conn.close()
                except Exception:
                    pass
                continue
            with self._conn_lock:
                old = self._conn
                self._conn = conn
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
            self._ready.set()
        try:
            self._listener.close()
        except Exception:
            pass

    def write(self, data) -> bool:
        if isinstance(data, np.ndarray):
            data = np.ascontiguousarray(data, dtype=np.int16).tobytes()
        elif isinstance(data, (bytes, bytearray, memoryview)):
            data = bytes(data)
        else:
            return False
        with self._conn_lock:
            conn = self._conn
            ready = self._ready.is_set()
        if conn is None or not ready:
            self._ready.wait(timeout=3.0)
            with self._conn_lock:
                conn = self._conn
        if conn is None:
            return False
        try:
            with self._send_lock:
                conn.sendall(data)
            return True
        except OSError:
            return False

    def stop(self):
        pass

    def close(self):
        self._closed.set()
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:
            pass
        try:
            self._listener.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        try:
            self._listener.close()
        except Exception:
            pass
