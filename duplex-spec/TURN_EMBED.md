# Turn-taking from frozen embeddings

Follow-up to the dissertation. Its conclusion was that the bottleneck for responsive
full-duplex dialogue is **turn-initiation prediction**. This experiment asks a sharper
question:

> Can a frozen embedding, from audio, text or both, tell when a speaker has finished,
> early enough for a decision in under 200 ms?

It reuses the dissertation's CANDOR pipeline: the train/eval split, the Mimi tokens, the
cached Moshi hidden states and the backbiter handoff labels. It replaces the earlier
"handoff within N frames, at every frame" target, where positives were very rare, with
standard event-based tasks that are close to balanced.

## Tasks

| Task | Anchor (decision time) | Positive vs negative | Question it answers |
|---|---|---|---|
| `pause` | first frame of mutual silence after A spoke alone | **shift** (B takes the turn) vs **hold** (A continues) | "Has the speaker finished?" |
| `overlap` | B's speech onset while A is talking | **interruption** (A yields) vs **backchannel** ("mhm", A continues) | "Should I stop talking?" |

All definitions are in `src/turn_embed/events.py`. Frames are 80 ms (Mimi rate).
Features at offset *k* use context up to *k* frames after the anchor and **never later**.
Offsets 0/1/2 correspond to deciding 0/80/160 ms after the anchor, which gives the
latency curve.

Each event also records `tx_agree`: whether its voice-activity label agrees with the
transcript handoffs from `candor_handoffs.py`. Use `--require-tx-agree` to probe on the
cleaner subset.

## Feature sets

| Name | Source | Notes |
|---|---|---|
| `va` | voice activity | timing-only baseline (cf. the dissertation's logistic regression) |
| `prosody` | audio (A) | explicit F0 slope, final pitch, energy taper, final lengthening |
| `moshi` | `pairs/` | frozen Moshi 4096-d temporal hidden state, already cached |
| `mimi` | `tokens/` | dequantised Mimi latents for A and B (last frame + 1 s mean) |
| `wavlm` | audio (A, B) | WavLM-base+, all 13 layers; the layer is chosen on train CV |
| `eg2_text_prefix` | transcript | EmbeddingGemma 2 on A's words so far (oracle ASR, lowercased, no punctuation) |
| `eg2_text_context` | transcript | EmbeddingGemma 2 on the last few utterances of both speakers, tagged A:/B: |
| `eg2_text_prefix_lag0.3` | transcript | same as prefix, with 300 ms of simulated ASR lag |
| `eg2_audio` | audio (A) | **experimental**: the input format wasn't verifiable when this was written, see below |

Features combine with `+`, e.g. `wavlm_off0+eg2_text_prefix_off0`.

## Setup (GPU box, same environment as the dissertation)

```bash
cd duplex-spec
source moshi-venv/bin/activate
pip install -r requirements-turn.txt
huggingface-cli login      # if google/embeddinggemma-2 asks for it
```

Inputs it expects (same layout as the main README):
`tokens/`, `tokens_eval/`, `pairs/`, `pairs_eval/`, `handoff_labels/`,
`handoff_labels_eval/`, plus the **CANDOR dataset root** for audio and transcripts.

> `handoff_labels/` (train) is not in the main README's download table. If you don't
> have it, regenerate it:
> `python scripts/candor_handoffs.py --manifest tokens/manifest.jsonl --candor-root "$CANDOR" --out handoff_labels/`

## Run

Run everything:

```bash
CANDOR="/path/to/Candor dataset" bash scripts/turn/run_all.sh
```

Run selected stages only:

```bash
CANDOR="/path/to/Candor dataset" STAGES="events va moshi probes" bash scripts/turn/run_all.sh
```

Or step by step (see each script's docstring):

1. `scripts/turn/01_make_events.py`: voice activity → `work/va/`, events → `work/events/`
2. `scripts/turn/02_extract_features.py --encoder <name>` → `work/features/<name>_off<k>/`
3. `scripts/turn/03_run_probes.py --task pause|overlap --sets ...` → `work/results/*.md|json`

Without the CANDOR audio, `01_make_events.py --va-source tokens` builds events from the
tokens alone. That covers `va`, `moshi` and `mimi` but not `wavlm`, `prosody` or `eg2_*`.

**Sanity checks to run first:**

- `scripts/turn/intonation_check.py`: does an encoder hear falling vs rising melody on
  the *same words*? Needs a few recorded or TTS `<name>_fall.wav` / `<name>_rise.wav`
  pairs.
- `scripts/turn/latency_bench.py`: streaming per-decision latency (batch size 1) for each
  encoder, on GPU and on CPU.

## Protocol

- The split is by conversation: 40 train and 10 eval, the dissertation split.
- Regularisation, and the layer for multi-layer encoders, are chosen by 5-fold
  conversation-grouped CV on **train only**.
- Reported metrics: ROC-AUC with a 95% bootstrap CI (resampling conversations), balanced
  accuracy and positive-class F1.

## Known limitations / things to validate on first run

- **EmbeddingGemma 2 audio.** Hugging Face was unreachable when this was written, so the
  audio call in `encoders.encode_eg2_audio` (`_audio_inputs`) is a best guess. Check it
  against the model card's audio example. Text uses the standard Sentence Transformers
  API.
- **Never use float16 for EmbeddingGemma 2.** The model card warns it gives NaN or
  silently degraded embeddings. The default is float32, and the code refuses float16.
- **Mimi latents are dequantised from tokens** (`decode_latent`), not taken from before
  quantisation. Good enough as a first comparison.
- **Text is oracle text.** CANDOR transcripts are utterance-level, so for an utterance
  still in progress at the decision time, the visible words are interpolated assuming a
  uniform speaking rate. This makes text an upper bound; `--lag-s` simulates ASR delay.
- **Moshi hidden states are not role-symmetric.** `pairs/` was extracted with ch0 as the
  user stream, so a flag for A==ch0 is appended.
- **Energy VAD settings.** Check the printed per-channel speech fractions in step 1.
  CANDOR channels usually carry one speaker each; if bleed between channels inflates
  activity, raise `--margin-db`.

## Next steps after the probe table

1. Train a small causal GRU on the best feature combination, over a sliding window of
   frames, outputting hold / shift / backchannel / interruption.
2. Deploy it as the trigger in the existing live Moshi demo (`scripts/audio_demo_triggers.py`)
   and compare gap-fill, engage and overlap against the probe trigger and vanilla Moshi.
3. Turn the `pause` and `overlap` events (plus a human-to-bot test set) into the released
   benchmark. Report false cut-in rate against response latency as operating curves.
