"""Per-channel voice activity (VA) at the 12.5 Hz Mimi frame rate.

Two sources:
  * energy_va(audio)  — energy VAD on the raw CANDOR audio (preferred; each speaker
                        has their own channel in CANDOR, so a per-channel VAD is enough)
  * token_va(tokens)  — the dissertation's heuristic: a frame is silent if its cb0
                        token equals the channel's most frequent cb0 token. Works with
                        only the downloaded tokens/, but is noisier.

Both return a bool array [2, T] (channel 0 = L, channel 1 = R), aligned so that frame
t covers audio [t*80ms, (t+1)*80ms) — the same alignment as the Mimi tokens.
"""
from __future__ import annotations

import numpy as np

from . import FRAME_RATE


def frame_rms_db(wav: np.ndarray, sr: int, sub: int = 4) -> np.ndarray:
    """RMS energy in dB on sub-frames (sub per 80 ms frame). wav: [n]. Returns [T, sub]."""
    hop = int(round(sr / FRAME_RATE))
    T = len(wav) // hop
    if T == 0:
        return np.zeros((0, sub), np.float32)
    subhop = hop // sub
    x = wav[: T * hop].astype(np.float64).reshape(T, hop)[:, : sub * subhop].reshape(T, sub, subhop)
    rms = np.sqrt((x ** 2).mean(axis=-1) + 1e-12)
    return (20 * np.log10(rms + 1e-12)).astype(np.float32)


def energy_va(wav2: np.ndarray, sr: int, margin_db: float = 15.0,
              min_db: float = -55.0, min_active_sub: int = 2) -> np.ndarray:
    """Energy VAD per channel. wav2: [2, n] float audio. Returns bool [2, T].

    Threshold per channel = max(noise_floor + margin_db, min_db), where noise_floor is the
    10th percentile of sub-frame energy (robust: conversations are >10% silence per
    channel). A frame is active if >= min_active_sub of its 4 sub-frames exceed it.
    """
    out = []
    for ch in range(wav2.shape[0]):
        db = frame_rms_db(wav2[ch], sr)
        if db.size == 0:
            out.append(np.zeros(0, bool))
            continue
        floor = np.percentile(db, 10)
        thr = max(floor + margin_db, min_db)
        out.append((db > thr).sum(axis=1) >= min_active_sub)
    T = min(len(o) for o in out)
    return np.stack([o[:T] for o in out])


def token_va(tokens: np.ndarray) -> np.ndarray:
    """Dissertation heuristic: cb0 != most frequent cb0 token. tokens: [2, Q, T]."""
    cb0 = tokens[:, 0, :]
    sil = [int(np.bincount(cb0[c]).argmax()) for c in range(cb0.shape[0])]
    return np.stack([cb0[c] != sil[c] for c in range(cb0.shape[0])])


def _runs(x: np.ndarray):
    """Yield (value, start, end_exclusive) runs of a 1-D bool array."""
    if len(x) == 0:
        return
    change = np.flatnonzero(np.diff(x.astype(np.int8))) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(x)]])
    for s, e in zip(starts, ends):
        yield bool(x[s]), int(s), int(e)


def smooth_va(va: np.ndarray, fill_gap: int = 1, min_burst: int = 2) -> np.ndarray:
    """Fill silent gaps <= fill_gap frames inside speech, then drop bursts < min_burst.

    Defaults (80 ms frames): bridge single-frame dropouts, drop 1-frame (80 ms) clicks.
    A short backchannel ("mm", ~200 ms) survives min_burst=2.
    """
    out = va.copy()
    for ch in range(out.shape[0]):
        x = out[ch]
        runs = list(_runs(x))
        for i, (v, s, e) in enumerate(runs):
            if not v and 0 < i < len(runs) - 1 and (e - s) <= fill_gap:
                x[s:e] = True
        for v, s, e in _runs(x.copy()):
            if v and (e - s) < min_burst:
                x[s:e] = False
    return out


def segments(va_ch: np.ndarray) -> list[tuple[int, int]]:
    """Active segments [(start, end_exclusive)] of one channel."""
    return [(s, e) for v, s, e in _runs(va_ch) if v]


def mimi_decode_va(tokens: np.ndarray, mimi, device: str = "cuda", chunk: int = 250,
                   margin_db: float = 15.0) -> np.ndarray:
    """Decode each channel's Mimi tokens back to 24 kHz audio, then run energy_va on it.

    Much more reliable than token_va (Mimi uses many different cb0 tokens for silence and
    background noise), and needs only the tokens/ — not the original CANDOR audio.
    Decoding is chunked (chunk frames = 20 s); seams only cost a few ms of audio.
    tokens: [2, Q, T]. mimi: a loaded moshi MimiModel. Returns bool [2, T].
    """
    import torch
    sr = int(mimi.sample_rate)
    hop = int(round(sr / FRAME_RATE))
    T = tokens.shape[2]
    wav = np.zeros((2, T * hop), np.float32)
    with torch.no_grad():
        for ch in range(2):
            for s in range(0, T, chunk):
                codes = torch.from_numpy(tokens[ch:ch + 1, :, s:s + chunk]).long().to(device)
                pcm = mimi.decode(codes)[0, 0].float().cpu().numpy()
                n = min(len(pcm), (min(T, s + chunk) - s) * hop)
                wav[ch, s * hop:s * hop + n] = pcm[:n]
    return energy_va(wav, sr, margin_db=margin_db)
