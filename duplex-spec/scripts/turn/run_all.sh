#!/usr/bin/env bash
# Full turn-embedding experiment. Run from duplex-spec/ on the GPU box.
#   CANDOR=/path/to/Candor\ dataset bash scripts/turn/run_all.sh
# Optional: STAGES="events va prosody moshi mimi wavlm eg2_text eg2_audio probes latency"
#           (default runs everything except eg2_audio, whose input API is unverified)
set -euo pipefail
: "${CANDOR:?set CANDOR to the CANDOR dataset root}"
export PYTHONPATH=src
DEV="${DEV:-cuda}"
OFF="${OFF:-0,1,2}"            # decision 0 / 80 / 160 ms after the anchor frame
STAGES="${STAGES:-events va prosody moshi mimi wavlm eg2_text probes latency}"
has() { [[ " $STAGES " == *" $1 "* ]]; }
X=scripts/turn/02_extract_features.py

if has events; then
  python scripts/turn/01_make_events.py --manifest tokens/manifest.jsonl --split train \
      --candor-root "$CANDOR" --handoff-labels handoff_labels/ --out work/
  python scripts/turn/01_make_events.py --manifest tokens_eval/manifest.jsonl --split eval \
      --candor-root "$CANDOR" --handoff-labels handoff_labels_eval/ --out work/
fi
has va       && python $X --encoder va --offsets "$OFF"
has prosody  && python $X --encoder prosody --offsets "$OFF" --candor-root "$CANDOR"
has moshi    && python $X --encoder moshi --offsets "$OFF" --pairs-dirs pairs/,pairs_eval/
has mimi     && python $X --encoder mimi --offsets "$OFF" --device "$DEV"
has wavlm    && python $X --encoder wavlm --offsets "$OFF" --candor-root "$CANDOR" --device "$DEV"
if has eg2_text; then
  python $X --encoder eg2_text --offsets "$OFF" --candor-root "$CANDOR" --device "$DEV" --text-field prefix
  python $X --encoder eg2_text --offsets "$OFF" --candor-root "$CANDOR" --device "$DEV" --text-field context
  python $X --encoder eg2_text --offsets 0 --candor-root "$CANDOR" --device "$DEV" --text-field prefix --lag-s 0.3
fi
has eg2_audio && python $X --encoder eg2_audio --offsets "$OFF" --candor-root "$CANDOR" --device "$DEV"

if has probes; then
  for k in ${OFF//,/ }; do
    SETS="va_off$k prosody_off$k moshi_off$k mimi_off$k wavlm_off$k eg2_text_prefix_off$k eg2_text_context_off$k \
          wavlm_off$k+eg2_text_prefix_off$k moshi_off$k+eg2_text_prefix_off$k mimi_off$k+eg2_text_prefix_off$k+prosody_off$k"
    python scripts/turn/03_run_probes.py --task pause   --sets $SETS
    cp work/results/pause.md "work/results/pause_off$k.md"
    python scripts/turn/03_run_probes.py --task overlap --sets $SETS
    cp work/results/overlap.md "work/results/overlap_off$k.md"
  done
  python scripts/turn/03_run_probes.py --task pause --require-tx-agree \
      --sets va_off0 moshi_off0 wavlm_off0 eg2_text_prefix_off0 wavlm_off0+eg2_text_prefix_off0
  python scripts/turn/03_run_probes.py --task pause --sets eg2_text_prefix_lag0.3_off0 eg2_text_prefix_off0
  cp work/results/pause.md work/results/pause_asr_lag.md
fi
has latency && python scripts/turn/latency_bench.py --encoders wavlm,mimi_stream,eg2_text --device "$DEV"
echo "done -> work/results/"
