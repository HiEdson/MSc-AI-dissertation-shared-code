"""Frozen feature extractors for turn-taking events.

Every encoder maps a list of events (+ one conversation's data) to an array
X [N, D] or, for multi-layer encoders, [N, L, D]. Context for an event ends at frame
f = event.frame + offset (inclusive) — nothing after that moment is ever used.

Features are ROLE-RELATIVE where possible: channel A (the floor holder) first, then B,
so a probe cannot just learn "left speaker talks more".

  name          input                 output
  va            voice activity        [N, 10]       timing baseline (like the dissertation LR)
  prosody       raw audio (A)         [N, 12]       explicit F0 / energy / lengthening
  mimi          tokens/ (Mimi codes)  [N, 2048]     dequantised Mimi latents, A+B, last + 1 s mean
  moshi         pairs/ (cached h_t)   [N, 4097]     frozen Moshi temporal hidden state (+ A==ch0 flag)
  wavlm         raw audio (A,B)       [N, 13, 1536] WavLM layers, mean of the last 400 ms of a 2 s window
  eg2_text      transcript            [N, 768]      EmbeddingGemma 2 on A's words / dialogue context
  eg2_audio     raw audio (A)         [N, 768]      EmbeddingGemma 2 audio embedding (EXPERIMENTAL API)

Heavy imports (torch, transformers, sentence_transformers, moshi, librosa) are lazy.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import FRAME_RATE, FRAME_SEC
from .text import Utt, dialogue_context, normalize, words_until


@dataclass
class ConvData:
    conv_id: str
    meta: dict                                   # manifest row (speaker_L / speaker_R, ...)
    va: np.ndarray                               # bool [2, T]
    audio: np.ndarray | None = None              # float32 [2, n] at `sr` (L, R)
    sr: int = 16000
    tokens_path: Path | None = None
    pairs_path: Path | None = None
    utts: list[Utt] | None = None
    cache: dict = field(default_factory=dict)

    def speaker_id(self, ch: int) -> str:
        return self.meta["speaker_L"] if ch == 0 else self.meta["speaker_R"]


def _end_frame(ev: dict, offset: int, T: int) -> int:
    return min(int(ev["frame"]) + offset, T - 1)


def _audio_window(conv: ConvData, ch: int, end_frame: int, seconds: float) -> np.ndarray:
    """Audio of channel ch ending at the END of frame end_frame, left-padded with zeros."""
    hop = int(round(conv.sr / FRAME_RATE))
    end = (end_frame + 1) * hop
    n = int(round(seconds * conv.sr))
    start = end - n
    x = conv.audio[ch, max(0, start):end]
    if start < 0:
        x = np.concatenate([np.zeros(-start, np.float32), x])
    if len(x) < n:                                  # past the end of the file
        x = np.concatenate([x, np.zeros(n - len(x), np.float32)])
    return x.astype(np.float32)


# ------------------------------------------------------------------ va (timing)
def encode_va(events, conv: ConvData, offset: int, **_) -> np.ndarray:
    va = conv.va
    T = va.shape[1]
    out = []
    for ev in events:
        f = _end_frame(ev, offset, T)
        row = []
        for ch in (ev["speaker"], ev["other"]):
            x = va[ch, : f + 1]
            cur = x[-1]
            run = 0
            for v in x[::-1]:
                if v != cur or run >= 100:
                    break
                run += 1
            row += [float(cur), run / 100.0]
            row += [float(x[-w:].mean()) for w in (12, 25, 62)]
        out.append(row)
    return np.asarray(out, np.float32)


# ------------------------------------------------------------------ prosody
def _semitones(f0, ref):
    return 12.0 * np.log2(np.maximum(f0, 1e-3) / max(ref, 1e-3))


def encode_prosody(events, conv: ConvData, offset: int, win_s: float = 1.6, **_) -> np.ndarray:
    import librosa
    hop = conv.sr // 100                                  # 10 ms
    out = []
    for ev in events:
        f = _end_frame(ev, offset, conv.va.shape[1])
        x = _audio_window(conv, ev["speaker"], f, win_s)
        f0, voiced, _ = librosa.pyin(x, fmin=60, fmax=500, sr=conv.sr,
                                     frame_length=1024, hop_length=hop)
        rms = librosa.feature.rms(y=x, frame_length=4 * hop, hop_length=hop)[0]
        edb = 20 * np.log10(rms + 1e-6)
        n = min(len(f0), len(edb))
        f0, voiced, edb = f0[:n], voiced[:n].astype(bool), edb[:n]
        last = slice(n - 50, n)                           # last 500 ms
        prior = slice(0, n - 50)
        fv = np.where(voiced, f0, np.nan)
        ref = np.nanmedian(fv) if np.isfinite(fv).any() else 150.0
        st = _semitones(np.nan_to_num(fv, nan=ref), ref)
        st[~voiced] = np.nan
        v_last = voiced[last]
        feats = [float(v_last.mean())]
        last_st, prior_st = st[last], st[prior]
        feats.append(float(np.nanmean(last_st) - np.nanmean(prior_st))
                     if np.isfinite(last_st).any() and np.isfinite(prior_st).any() else 0.0)
        idx = np.flatnonzero(np.isfinite(last_st))
        feats.append(float(np.polyfit(idx / 100.0, last_st[idx], 1)[0]) if len(idx) >= 5 else 0.0)
        vidx = np.flatnonzero(voiced)
        feats.append(float(st[vidx[-1]]) if len(vidx) else 0.0)          # final F0 vs median
        tail = edb[last]
        feats.append(float(np.polyfit(np.arange(len(tail)) / 100.0, tail, 1)[0]))
        feats.append(float(edb[n - 30:].mean() - edb[: n - 30].mean()))
        # final voiced stretch duration (lengthening proxy) and time since last voicing
        run = 0
        if len(vidx):
            j = vidx[-1]
            while j >= 0 and voiced[j]:
                run += 1; j -= 1
            since = (n - 1 - vidx[-1]) / 100.0
        else:
            since = win_s
        feats += [run / 100.0, since]
        feats += [float(np.nanstd(st)) if np.isfinite(st).any() else 0.0,
                  float(voiced.mean()), float(edb.max() - edb[n - 10:].mean()),
                  float(np.isfinite(last_st).any())]
        out.append(np.nan_to_num(np.asarray(feats, np.float32)))
    return np.stack(out)


# ------------------------------------------------------------------ mimi latents
def _mimi_latents(conv: ConvData, device: str) -> np.ndarray:
    """[2, 512, T] dequantised Mimi latent per channel from the cached tokens."""
    if "mimi" in conv.cache:
        return conv.cache["mimi"]
    import torch
    from moshi.models import loaders
    if "mimi_model" not in _MODELS:
        ckpt = loaders.CheckpointInfo.from_hf_repo(loaders.DEFAULT_REPO)
        _MODELS["mimi_model"] = ckpt.get_mimi(device=device)
    mimi = _MODELS["mimi_model"]
    tokens = np.load(conv.tokens_path)                   # [2, Q, T]
    lat = []
    with torch.no_grad():
        for ch in range(2):
            codes = torch.from_numpy(tokens[ch][None]).long().to(device)   # [1, Q, T]
            dec = getattr(mimi, "decode_latent", None)
            z = dec(codes) if dec is not None else mimi.quantizer.decode(codes)
            lat.append(z[0].float().cpu().numpy())
    out = np.stack(lat)
    conv.cache["mimi"] = out
    return out


def encode_mimi(events, conv: ConvData, offset: int, device: str = "cuda",
                mean_frames: int = 12, **_) -> np.ndarray:
    z = _mimi_latents(conv, device)                      # [2, D, T]
    T = z.shape[2]
    out = []
    for ev in events:
        f = _end_frame(ev, offset, T)
        lo = max(0, f - mean_frames + 1)
        parts = []
        for ch in (ev["speaker"], ev["other"]):
            parts += [z[ch, :, f], z[ch, :, lo:f + 1].mean(axis=1)]
        out.append(np.concatenate(parts))
    return np.asarray(out, np.float16)


# ------------------------------------------------------------------ moshi hidden
def encode_moshi(events, conv: ConvData, offset: int, **_) -> np.ndarray:
    d = np.load(conv.pairs_path)
    feats, frames = d["feats"], d["frames"]
    row_of = {int(fr): i for i, fr in enumerate(frames)}
    out = []
    for ev in events:
        f = int(ev["frame"]) + offset
        r = row_of.get(f)
        if r is None:                                     # warm-up frames: nearest earlier
            earlier = frames[frames <= f]
            r = row_of[int(earlier[-1])] if len(earlier) else 0
        out.append(np.concatenate([feats[r].astype(np.float32), [float(ev["speaker"] == 0)]]))
    return np.asarray(out, np.float16)


# ------------------------------------------------------------------ wavlm
def encode_wavlm(events, conv: ConvData, offset: int, device: str = "cuda",
                 model_id: str = "microsoft/wavlm-base-plus", win_s: float = 2.0,
                 pool_s: float = 0.4, batch: int = 32, **_) -> np.ndarray:
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel
    assert conv.sr == 16000, "WavLM expects 16 kHz audio"
    key = ("wavlm", model_id)
    if key not in _MODELS:
        _MODELS[key] = (AutoFeatureExtractor.from_pretrained(model_id),
                        WavLMModel.from_pretrained(model_id).to(device).eval())
    fe, model = _MODELS[key]
    n_pool = int(pool_s * 50)                             # WavLM runs at 50 Hz
    T = conv.va.shape[1]
    out = []
    for s in range(0, len(events), batch):
        chunk = events[s:s + batch]
        wavs = []
        for ev in chunk:
            f = _end_frame(ev, offset, T)
            wavs += [_audio_window(conv, ev["speaker"], f, win_s),
                     _audio_window(conv, ev["other"], f, win_s)]
        inp = fe(wavs, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            hs = model(inp["input_values"].to(device), output_hidden_states=True).hidden_states
        H = torch.stack(hs, 1)[:, :, -n_pool:, :].mean(2)          # [2b, L, D]
        H = H.float().cpu().numpy().reshape(len(chunk), 2, H.shape[1], H.shape[2])
        out.append(np.concatenate([H[:, 0], H[:, 1]], axis=-1))    # [b, L, 2D]
    return np.concatenate(out).astype(np.float16)


# ------------------------------------------------------------------ EmbeddingGemma 2
def _load_st(model_id: str, device: str, dtype: str):
    import torch
    from sentence_transformers import SentenceTransformer
    if dtype == "float16":
        raise ValueError("EmbeddingGemma 2 model card: activations overflow float16 and "
                         "silently give NaN/degraded embeddings. Use float32 or bfloat16.")
    key = ("st", model_id, device, dtype)
    if key not in _MODELS:
        _MODELS[key] = SentenceTransformer(model_id, device=device,
                                           model_kwargs={"torch_dtype": getattr(torch, dtype)})
    return _MODELS[key]


def encode_eg2_text(events, conv: ConvData, offset: int, device: str = "cuda",
                    model_id: str = "google/embeddinggemma-2", dtype: str = "float32",
                    text_field: str = "prefix", dim: int | None = None,
                    lag_s: float = 0.0, prompt: str | None = None, batch: int = 64,
                    **_) -> np.ndarray:
    """text_field: 'prefix' = A's recent words; 'context' = both speakers, tagged A:/B:.
    lag_s simulates ASR latency (only text older than lag_s is visible)."""
    model = _load_st(model_id, device, dtype)
    texts = []
    for ev in events:
        t = (int(ev["frame"]) + offset + 1) * FRAME_SEC - lag_s
        spk = conv.speaker_id(ev["speaker"])
        if text_field == "prefix":
            txt, _ = words_until(conv.utts, spk, t)
        else:
            txt = dialogue_context(conv.utts, spk, t)
        texts.append(normalize(txt) or "(silence)")
    kw = {}
    prompts = getattr(model, "prompts", {}) or {}
    if prompt is not None:
        kw["prompt"] = prompt
    elif "Classification" in prompts:
        kw["prompt_name"] = "Classification"
    X = model.encode(texts, batch_size=batch, convert_to_numpy=True,
                     normalize_embeddings=True, show_progress_bar=False, **kw)
    if dim:
        X = X[:, :dim]
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return X.astype(np.float32)


def encode_eg2_audio(events, conv: ConvData, offset: int, device: str = "cuda",
                     model_id: str = "google/embeddinggemma-2", dtype: str = "float32",
                     win_s: float = 2.0, batch: int = 16, **_) -> np.ndarray:
    """EXPERIMENTAL: the audio input format for EmbeddingGemma 2 could not be verified when
    this was written (Hugging Face was unreachable). The call below is a best guess;
    check the model card's audio example and adapt `_audio_inputs` if it fails."""
    model = _load_st(model_id, device, dtype)
    T = conv.va.shape[1]

    def _audio_inputs(wavs):
        return [{"audio": w, "sampling_rate": conv.sr} for w in wavs]

    out = []
    for s in range(0, len(events), batch):
        wavs = [_audio_window(conv, ev["speaker"], _end_frame(ev, offset, T), win_s)
                for ev in events[s:s + batch]]
        try:
            X = model.encode(_audio_inputs(wavs), convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                "EmbeddingGemma 2 audio encode failed. Open the model card's audio usage "
                "example and update encoders.encode_eg2_audio._audio_inputs to match. "
                f"Original error: {type(e).__name__}: {e}") from e
        out.append(X)
    return np.concatenate(out).astype(np.float32)


_MODELS: dict = {}

ENCODERS = {
    "va": (encode_va, set()),
    "prosody": (encode_prosody, {"audio"}),
    "mimi": (encode_mimi, {"tokens"}),
    "moshi": (encode_moshi, {"pairs"}),
    "wavlm": (encode_wavlm, {"audio"}),
    "eg2_text": (encode_eg2_text, {"text"}),
    "eg2_audio": (encode_eg2_audio, {"audio"}),
}


def run_encoder(name: str, events, conv: ConvData, offset: int, **kw):
    fn, _ = ENCODERS[name]
    t0 = time.perf_counter()
    X = fn(events, conv, offset, **kw)
    ms = 1000 * (time.perf_counter() - t0) / max(len(events), 1)
    return X, ms
