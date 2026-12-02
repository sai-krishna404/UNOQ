#!/usr/bin/env bash
# deploy_board.sh — ship the assistant to the UNO Q and start it on boot.
#
# Usage:
#   ./deploy_board.sh                      # default: adb transport
#   ./deploy_board.sh --via ssh --host 192.168.1.50
#   ./deploy_board.sh --via adb --no-restart
#
# The board runs Yocto Linux. Default SSH user is root; default remote dir
# is /opt/uno (matches unoq.service.template).
set -euo pipefail

VIA="adb"
HOST=""
USER="root"
REMOTE_DIR="/opt/uno"
SERVICE_USER="root"
RESTART=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --via) VIA="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --user) USER="$2"; shift 2 ;;
    --remote-dir) REMOTE_DIR="$2"; shift 2 ;;
    --no-restart) RESTART=0; shift ;;
    *) echo "unknown arg: $1"; exit 2 ;;
  esac
done

SRC="$(cd "$(dirname "$0")" && pwd)"
FILES=(brain.py intent.py splitter.py speech.py stt_backends.py tts.py wakeword.py \
       music_player.py youtube_player.py youtube_client.py audio_playback.py audio_aec.py \
       audio_processing.py music_cache.py playlist_manager.py ha_client.py question_call.py \
       led_matrix.py board_audio.py board_mic.py board_output.py audio_diag.py requirements.txt install_linux_deps.sh)

if [[ "$VIA" == "adb" ]]; then
  command -v adb >/dev/null || { echo "adb not found"; exit 1; }
  RSH=("adb" "shell")
  PUSH=("adb" "push")
  SSH() { adb shell "$*"; }
  SH() { adb shell "$*"; }
elif [[ "$VIA" == "ssh" ]]; then
  command -v ssh >/dev/null || { echo "ssh not found"; exit 1; }
  TARGET="${USER}@${HOST}"
  SH() { ssh "$TARGET" "$*"; }
else
  echo "unknown --via '$VIA'"; exit 2
fi

echo "==> Transport: $VIA  Remote: $REMOTE_DIR"

echo "==> Creating remote dirs"
SH "mkdir -p $REMOTE_DIR/models/sherpa"

echo "==> Syncing source"
for f in "${FILES[@]}"; do
  if [[ -f "$SRC/$f" ]]; then
    if [[ "$VIA" == "adb" ]]; then
      adb push "$SRC/$f" "$REMOTE_DIR/$f" >/dev/null
    else
      scp "$SRC/$f" "$TARGET:$REMOTE_DIR/$f"
    fi
  fi
done
if [[ -f "$SRC/.env" ]]; then
  [[ "$VIA" == "adb" ]] && adb push "$SRC/.env" "$REMOTE_DIR/.env" >/dev/null \
                        || scp "$SRC/.env" "$TARGET:$REMOTE_DIR/.env"
fi

echo "==> Installing systemd unit"
SH "cat > /etc/systemd/system/unoq.service <<'UNIT'
$(sed "s|{{REMOTE_DIR}}|$REMOTE_DIR|g; s|{{SERVICE_USER}}|$SERVICE_USER|g" "$SRC/unoq.service.template")
UNIT
systemctl daemon-reload"

if [[ "$RESTART" -eq 1 ]]; then
  echo "==> Enabling and starting unoq.service"
  SH "systemctl enable unoq.service && systemctl restart unoq.service"
  sleep 2
  SH "systemctl status unoq.service --no-pager -l | head -n 20"
else
  echo "==> Service installed (not started, --no-restart)"
fi

echo "==> Done. Full log: journalctl -u unoq.service -f"
