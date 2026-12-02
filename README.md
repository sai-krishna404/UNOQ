# UNOQ Voice Assistant

A local-first, hands-free voice assistant built for the **Arduino UNO Q** single-board computer. It listens for a wake word, transcribes speech, understands intent, controls a home (via Home Assistant), and plays music — all running on the board itself.

## Hardware target

Built and deployed on the **Arduino UNO Q**:

| | |
|---|---|
| Compute | Qualcomm **QRB2210** quad-core + **STM32U585** MCU |
| Memory | 4 GB RAM / 32 GB eMMC |
| Connectivity | Wi-Fi 5 + Bluetooth 5.1 |
| I/O | USB-C DisplayPort, 8×13 LED matrix, RGB LEDs |
| OS | Linux (Yocto) on aarch64 |

## Features

- **Wake-word detection** with an ALSA-based `arecord` capture path on the board (or `sounddevice` elsewhere).
- **Speech-to-text** with automatic backend selection: `sherpa-onnx` on the board, `whisper.cpp` (Metal) on Apple Silicon, `whisper.cpp` (CPU) elsewhere.
- **Semantic intent engine** (`intent.py`) — an embedding-based classifier (`all-MiniLM-L6-v2`) that resolves `intent` + `appliance` / `room` / `action` / `value` slots, with negation handling, typo/contraction normalization, and cached embeddings.
- **Home control** through the Home Assistant REST API (`ha_client.py`), with auto-discovery plus optional manual entity mapping.
- **Music playback** (local search + YouTube) with a playback cache and playlist support.
- **Text-to-speech** via in-process Sherpa/piper, falling back to the piper binary.
- **Acoustic echo cancellation** (PipeWire/`pactl` on Linux, WebRTC on macOS) for barge-in.
- **LED matrix feedback** (recording / processing / speaking) over the Arduino Router bridge.
- **Board deployment** over `adb` or `ssh`, installed as a `systemd` service.

## Platform support

| Platform | Status | Notes |
|---|---|---|
| **Arduino UNO Q** (QRB2210/QCM2290, aarch64 Linux) | **Primary target** | Board mic via `arecord`, ALSA/`amixer` codec setup, LED matrix, `systemd` service, `adb`/`ssh` deploy. |
| **macOS (Apple Silicon)** | Development supported | `whisper.cpp` Metal STT; Mac audio bridge (`mac_audio_bridge.py` + `UNOQ_OUTPUT_MAC=1`) to hear output during board testing; WebRTC AEC. |
| **Generic Linux x86_64** | Partial | CPU `whisper.cpp` + `sounddevice` work; board-specific scripts (`setup_playback.sh`, `led_matrix.py`, deploy) do not apply. |
| **Windows** | **Not supported** | Relies on POSIX audio (`arecord`/`amixer`/`pactl`), Unix sockets and `systemd`. |

The board is detected automatically from `/proc/device-tree` (`qrb2210`, `qcm2290`, `imola`, `unoq`, `arduino,uno`).

## Project layout (key files)

| File | Purpose |
|---|---|
| `brain.py` | Main entrypoint / orchestration loop |
| `intent.py` | Semantic intent + slot classifier |
| `speech.py`, `stt_backends.py` | STT pipeline and backends (Metal / QNN / Sherpa / CPU) |
| `wakeword.py`, `splitter.py` | Wake-word detection and streaming splitter |
| `tts.py` | Text-to-speech |
| `audio_aec.py`, `audio_playback.py`, `audio_processing.py` | AEC and playback |
| `board_audio.py`, `board_mic.py`, `board_output.py` | UNO Q audio routing |
| `led_matrix.py` | 8×13 LED-matrix feedback |
| `music_player.py`, `music_cache.py`, `playlist_manager.py` | Music playback |
| `youtube_client.py`, `youtube_player.py` | YouTube search/stream |
| `ha_client.py`, `question_call.py` | Home Assistant control and LLM Q&A |
| `deploy_board.sh`, `unoq.service.template` | Deployment + `systemd` unit |
| `install_linux_deps.sh`, `setup_playback.sh` | Board dependency and codec setup |

## Setup

### 1. Python environment

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate (assistant itself is not supported on Windows)
pip install -r requirements.txt
```

On the **UNO Q board**, also install the Linux-specific extras:

```bash
bash install_linux_deps.sh
```

### 2. Configuration

```bash
cp .env.example .env
# then edit .env and add your API keys / Home Assistant details
```

### 3. Models (not committed to the repo)

Large models and binaries are git-ignored and must be fetched separately:

- **whisper.cpp** — clone and build it into `./whisper.cpp` (the code expects `whisper.cpp/build/bin/whisper-cli` and models in `whisper.cpp/models/`).
- **STT model** — e.g. `ggml-large-v3-turbo-q5_0.bin` in `whisper.cpp/models/` (override with `UNOQ_STT_MODEL`).
- **TTS voice** — `tts_models/vits-piper-en_GB-alan-low/` (override with `UNOQ_TTS_MODEL_DIR`), or let it download the piper binary.

### 4. Run

```bash
python brain.py
```

## Deploy to the board

The board runs Yocto Linux; the default SSH user is `root`.

```bash
# over adb
./deploy_board.sh

# over ssh
./deploy_board.sh --via ssh --host 192.168.1.50
```

This syncs the source to `/opt/uno`, installs `unoq.service`, and starts it on boot. Logs: `journalctl -u unoq.service -f`.

## License

Released under the [MIT License](LICENSE).


