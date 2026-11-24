"""turn_embed — can a frozen embedding predict end-of-turn?

Follow-up to the duplex-spec dissertation work. The dissertation concluded that the
bottleneck for responsive full-duplex dialogue is *turn-initiation prediction*. This
package builds a clean, VAP-style evaluation of that question on CANDOR and compares
frozen representations (Moshi hidden states, Mimi latents, WavLM, EmbeddingGemma 2
text/audio, explicit prosody, voice-activity timing) with linear probes.

Pure-logic modules (numpy only, unit-tested):
    activity   per-channel voice activity at the Mimi 12.5 Hz frame rate
    events     pause (hold/shift) and overlap (backchannel/interruption) events
    text       transcript loading + text-prefix-at-time-t
    probe      grouped-CV linear probes, metrics, bootstrap CIs

Heavy encoders live in turn_embed.encoders and import torch/transformers lazily.
See TURN_EMBED.md at the repo root for the full workflow.
"""

FRAME_RATE = 12.5          # Mimi / Moshi frame rate (Hz)
FRAME_SEC = 1.0 / FRAME_RATE  # 80 ms
