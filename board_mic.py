"""
board_mic.py — Board-mic InputStream for UNO Q.

sounddevice on the UNO Q exposes no input device: the on-board MAX9814 mic
(landing on the codec's Mic2 input) is only reachable through ALSA directly:

    arecord -D hw:0,0 -f S16_LE -r 16000 -c 1 -t raw

This module provides a drop-in replacement for sd.InputStream with the same
start()/stop()/close() contract and callback(indata, frames, time_info, status)
signature. It runs a background thread that pipes arecord output through a
streaming high-pass filter (kills the ~50 Hz mains hum that dominates the
MAX9814 capture) before invoking the callback.

setup_board_mic() applies the mixer routing needed for the Mic2 input chain.
"""

import os
import subprocess
import threading

import numpy as np

try:
    from scipy import signal as sg
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

DEFAULT_DEVICE = "hw:0,0"
DEFAULT_RATE = 16000
HPF_CUTOFF = 150.0

# Mixer commands for the Mic2 (MAX9814) capture chain. Source of truth:
# /usr/share/alsa/ucm2/Qualcomm/qcm2290/HiFi.conf and setup_mic.sh.
_MIC_MIXER_CMDS = [
    ('ADC2 MUX', 'INP2'),
    ('ADC2 Volume', '4'),
    ('ADC2 Switch', 'on'),
    ('ADC2_MIXER Switch', 'on'),
    ('TX DEC0 MUX', 'SWR_MIC'),
    ('TX SMIC MUX0', 'SWR_MIC1'),
    ('TX_AIF1_CAP Mixer DEC0', 'on'),
    ('DEC0 MODE', 'ADC_HIGH_PERF'),
    ('MultiMedia1 Mixer TX_CODEC_DMA_TX_3', 'on'),
]


def setup_board_mic(volume: int = 2) -> None:
    """Apply mixer routing so the Mic2 (MAX9814) input feeds the codec."""
    for ctl, val in _MIC_MIXER_CMDS:
        if ctl == 'ADC2 Volume':
            val = str(volume)
        try:
            subprocess.run(
                ['amixer', '-c', '0', 'cset', f'name={ctl}', val],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=3,
            )
        except Exception:
            pass


class InputStream:
    """sounddevice-compatible input stream backed by arecord + streaming HPF.

    callback(indata, frames, time_info, status) receives int16 ndarray of
    shape (blocksize, 1) with the high-pass filtered mic signal.
    """

    def __init__(self, samplerate=DEFAULT_RATE, blocksize=480, dtype='int16',
                 channels=1, device=None, latency=None, callback=None,
                 hpf_cutoff=HPF_CUTOFF, gain=None, **kwargs):
        self.samplerate = int(samplerate)
        self.blocksize = int(blocksize)
        self.channels = int(channels)
        self.device = device if device else DEFAULT_DEVICE
        self.callback = callback
        self._hpf_cutoff = hpf_cutoff
        if gain is None:
            try:
                gain = float(os.environ.get("UNOQ_MIC_GAIN", "0.5"))
            except Exception:
                gain = 0.5
        self._gain = float(gain)
        self._proc = None
        self._thread = None
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._sos = None
        self._zi = None
        if _HAS_SCIPY and hpf_cutoff > 0:
            nyquist = samplerate / 2.0
            self._sos = sg.butter(4, hpf_cutoff / nyquist, btype='high', output='sos')

    def _reset_filter_state(self):
        if self._sos is not None:
            self._zi = sg.sosfilt_zi(self._sos) * 0.0
            self._zi = np.zeros((self._sos.shape[0], 2))
        else:
            self._zi = None

    def _apply_hpf(self, pcm: np.ndarray) -> np.ndarray:
        x = pcm.astype(np.float64)
        if self._sos is not None:
            x, self._zi = sg.sosfilt(self._sos, x, zi=self._zi)
        if self._gain != 1.0:
            x = x * self._gain
        return np.clip(np.rint(x), -32768, 32767).astype(np.int16)

    def _run(self):
        self._stop_evt.clear()
        self._reset_filter_state()
        try:
            self._proc = subprocess.Popen(
                ['arecord', '-D', self.device, '-f', 'S16_LE',
                 '-r', str(self.samplerate), '-c', str(self.channels),
                 '-t', 'raw'],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
        except Exception as e:
            print(f"[board_mic] arecord spawn failed: {e}")
            return

        time_info = {"inputBufferAdcTime": 0.0, "currentTime": 0.0}
        status = 0
        block_bytes = self.blocksize * self.channels * 2
        try:
            while not self._stop_evt.is_set():
                raw = self._proc.stdout.read(block_bytes)
                if not raw:
                    break
                frames = np.frombuffer(raw, dtype='<i2').astype(np.int16)
                frames = self._apply_hpf(frames)
                indata = frames.reshape(-1, self.channels)
                if self.callback is not None:
                    try:
                        self.callback(indata, self.blocksize, time_info, status)
                    except Exception:
                        pass
        except Exception:
            pass
        finally:
            try:
                self._proc.terminate()
            except Exception:
                pass

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self):
        self._stop_evt.set()

    def close(self):
        self._stop_evt.set()
        with self._lock:
            if self._proc is not None:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            self._proc = None
            self._thread = None


def use_board_mic() -> bool:
    """True when the on-board arecord mic must be used instead of sounddevice.

    On the UNO Q the MAX9814 mic is only reachable via ALSA hw:0,0; sounddevice
    (via PipeWire) exposes virtual input devices that return silence. Detect the
    board by device-tree first, and fall back to "no real sounddevice input".
    """
    if _is_unoq_platform():
        return True
    try:
        import sounddevice as sd
        for dev in sd.query_devices():
            if dev.get("max_input_channels", 0) > 0:
                return False
        return True
    except Exception:
        return True


def _is_unoq_platform() -> bool:
    """Detect the QRB2210/QCM2290 'imola' board via the device-tree."""
    import platform
    if platform.system().lower() != "linux":
        return False
    for f in ("model", "compatible"):
        try:
            with open(f"/proc/device-tree/{f}", "r") as fh:
                text = fh.read().lower()
        except Exception:
            continue
        if any(k in text for k in ("qrb2210", "qcm2290", "imola", "unoq", "arduino,uno")):
            return True
    return False


def get_input_stream(samplerate, blocksize, callback, hpf_cutoff=HPF_CUTOFF,
                     device=None, **kwargs):
    """Factory used by wakeword.py: on the board always the arecord stream."""
    return InputStream(
        samplerate=samplerate,
        blocksize=blocksize,
        dtype='int16',
        channels=1,
        device=device,
        callback=callback,
        hpf_cutoff=hpf_cutoff,
        **kwargs,
    )
