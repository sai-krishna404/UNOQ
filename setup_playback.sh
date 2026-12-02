#!/bin/sh
# setup_playback.sh — enable the codec RX path (UCM HiFi + Headphone enable seqs).
#
# Source of truth: /usr/share/alsa/ucm2/Qualcomm/qcm2290/HiFi.conf and the
# included codec enable sequences. Playback PCMs on the UNO Q:
#   hw:0,0 = MultiMedia1 (Headphones)   hw:0,1 = MultiMedia2 (LineOut)
# Capture stays on hw:0,0 (MultiMedia1) via TX_CODEC_DMA_TX_3.
#
# IMPORTANT: playback must run at 48 kHz (the DSP clock). 16 kHz files must be
# resampled to 48k before aplay or you get "Invalid argument".
amixer -c 0 cset name='RX_CODEC_DMA_RX_0 Audio Mixer MultiMedia1' on >/dev/null 2>&1
amixer -c 0 cset name='RX_CODEC_DMA_RX_0 Audio Mixer MultiMedia2' on >/dev/null 2>&1
amixer -c 0 cset name='RX_HPH PWR Mode' LOHIFI >/dev/null 2>&1
amixer -c 0 cset name='RX HPH Mode' CLS_H_ULP >/dev/null 2>&1
amixer -c 0 cset name='RX_MACRO RX0 MUX' AIF1_PB >/dev/null 2>&1
amixer -c 0 cset name='RX_MACRO RX1 MUX' AIF1_PB >/dev/null 2>&1
amixer -c 0 cset name='RX INT0_1 MIX1 INP0' RX0 >/dev/null 2>&1
amixer -c 0 cset name='RX INT1_1 MIX1 INP0' RX1 >/dev/null 2>&1
amixer -c 0 cset name='RX INT0 DEM MUX' CLSH_DSM_OUT >/dev/null 2>&1
amixer -c 0 cset name='RX INT1 DEM MUX' CLSH_DSM_OUT >/dev/null 2>&1
amixer -c 0 cset name='RX_COMP1 Switch' on >/dev/null 2>&1
amixer -c 0 cset name='RX_COMP2 Switch' on >/dev/null 2>&1
amixer -c 0 cset name='HPHL_RDAC Switch' on >/dev/null 2>&1
amixer -c 0 cset name='HPHR_RDAC Switch' on >/dev/null 2>&1
amixer -c 0 cset name='HPHL Switch' on >/dev/null 2>&1
amixer -c 0 cset name='HPHR Switch' on >/dev/null 2>&1
amixer -c 0 cset name='HPHR_COMP Switch' off >/dev/null 2>&1
amixer -c 0 cset name='HPHL_COMP Switch' off >/dev/null 2>&1
amixer -c 0 cset name='HPHL Volume' 20 >/dev/null 2>&1
amixer -c 0 cset name='HPHR Volume' 20 >/dev/null 2>&1
amixer -c 0 cset name='RX_RX0 Digital Volume' 84 >/dev/null 2>&1
amixer -c 0 cset name='RX_RX1 Digital Volume' 84 >/dev/null 2>&1
echo 'playback chain applied (UCM Headphone path, 48k)'
