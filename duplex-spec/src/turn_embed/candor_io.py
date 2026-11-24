"""CANDOR / dissertation-artefact I/O shared by the scripts/turn/ pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_manifest(path: Path) -> dict[str, dict]:
    convs = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            convs[d["conv_id"]] = d
    return convs


def conv_audio_path(candor_root: Path, conv_id: str) -> Path:
    """<root>/<conv>/processed/<conv>.mp3 (falls back to the largest mp3 there)."""
    proc = Path(candor_root) / conv_id / "processed"
    exact = proc / f"{conv_id}.mp3"
    if exact.exists():
        return exact
    mp3s = sorted(proc.glob("*.mp3"), key=lambda p: p.stat().st_size)
    if not mp3s:
        raise FileNotFoundError(f"no mp3 under {proc}")
    return mp3s[-1]


def load_audio(candor_root: Path, conv_id: str, sr: int = 16000) -> np.ndarray:
    """Stereo [2, n] float32 at sr. Channel 0 = L, 1 = R, as in candor_preprocess.py."""
    import librosa
    wav, _ = librosa.load(str(conv_audio_path(candor_root, conv_id)), sr=sr, mono=False)
    if wav.ndim != 2 or wav.shape[0] != 2:
        raise ValueError(f"{conv_id}: expected stereo audio, got {wav.shape}")
    return wav.astype(np.float32)


def transcript_path(candor_root: Path, conv_id: str, turn_model: str) -> Path:
    return Path(candor_root) / conv_id / "transcription" / f"transcript_{turn_model}.csv"


def read_events(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
