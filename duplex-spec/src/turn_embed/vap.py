"""Voice Activity Projection (VAP) targets and event scores, adapted to 80 ms frames.

VAP (Ekstedt & Skantze, 2022): at every frame t, predict both speakers' voice activity
over the next ~2 s, discretised into 4 bins per speaker -> 8 binary bins -> one of 256
"future states". Turn-taking decisions are then read off the predicted distribution.

Bins (frames after t): [1..3], [4..8], [9..15], [16..25]  = 0-240, 240-640, 640-1200,
1200-2000 ms. A bin is active if the speaker is active in >= half of its frames.

State bit layout: bit (ch * 4 + b) is speaker ch's bin b, ch in {0, 1}, b in 0..3.
"""
from __future__ import annotations

import numpy as np

BIN_FRAMES = (3, 5, 7, 10)          # 240, 400, 560, 800 ms  -> 2.0 s horizon
HORIZON = int(sum(BIN_FRAMES))      # 25 frames
N_STATES = 256
_EDGES = np.concatenate([[0], np.cumsum(BIN_FRAMES)])     # 0 3 8 15 25


def state_table() -> np.ndarray:
    """[256, 2, 4] bool: activity of (speaker, bin) for every state index."""
    s = np.arange(N_STATES)
    bits = (s[:, None] >> np.arange(8)[None, :]) & 1
    return bits.reshape(N_STATES, 2, 4).astype(bool)


TABLE = state_table()


def swap_map() -> np.ndarray:
    """perm[s] = index of state s with the two speakers swapped."""
    sw = TABLE[:, ::-1, :].reshape(N_STATES, 8)
    return (sw * (1 << np.arange(8))).sum(1).astype(np.int64)


SWAP = swap_map()


def encode_states(va: np.ndarray) -> np.ndarray:
    """va: bool [2, T] -> int64 [T] future-state label per frame (-1 where the 2 s window
    runs past the end). Frame t's label describes frames t+1 .. t+HORIZON."""
    T = va.shape[1]
    c = np.concatenate([np.zeros((2, 1)), np.cumsum(va, axis=1)], axis=1)   # [2, T+1]
    lab = np.full(T, -1, np.int64)
    t = np.arange(T - HORIZON)
    code = np.zeros(len(t), np.int64)
    for ch in range(2):
        for b in range(4):
            lo, hi = t + 1 + _EDGES[b], t + 1 + _EDGES[b + 1]       # frames [lo, hi)
            frac = (c[ch, hi] - c[ch, lo]) / BIN_FRAMES[b]
            code |= (frac >= 0.5).astype(np.int64) << (ch * 4 + b)
    lab[: len(t)] = code
    return lab


def _ratio(bins):
    """Per-state share of activity belonging to speaker B vs A over the given bins:
    vB / (vA + vB), 0.5 when neither is active."""
    a = TABLE[:, 0, bins].mean(1)
    b = TABLE[:, 1, bins].mean(1)
    return np.where(a + b > 0, b / np.maximum(a + b, 1e-9), 0.5)


# per-state score that B (channel 1) holds the near / later future, for A = channel 0
SCORE_NOW = _ratio([0, 1])          # 0-640 ms
SCORE_FUTURE = _ratio([2, 3])       # 640-2000 ms


def event_scores(probs: np.ndarray, speaker: np.ndarray) -> dict:
    """probs: [N, 256] predicted state distribution at each event's decision frame.
    speaker: [N] channel of A (the floor holder). Returns P(B takes over) per event for
    the 'now' and 'future' readouts (higher = shift / interruption)."""
    p = probs.copy()
    flip = speaker == 1
    p[flip] = p[flip][:, SWAP]          # re-express so that A is channel 0
    return {"now": p @ SCORE_NOW, "future": p @ SCORE_FUTURE}
