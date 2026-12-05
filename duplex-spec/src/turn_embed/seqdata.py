"""Frame-level data for the sequence models: cached Mimi latents + voice activity."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .candor_io import load_manifest


def load_manifests(spec: str) -> dict:
    """Comma-separated manifest paths -> {conv_id: row}, with row['_dir'] = manifest dir."""
    out = {}
    for m in spec.split(","):
        if m and Path(m).exists():
            for cid, row in load_manifest(Path(m)).items():
                row["_dir"] = str(Path(m).parent)
                out[cid] = row
    return out


def default_cache_dir(work: Path) -> Path:
    return Path("/content/mimi_cache") if Path("/content").is_dir() else work / "mimi_cache"


def cache_latents(conv_ids, manifests, cache_dir: Path, device: str):
    """Make sure cache_dir/<conv>.npy ([2, 512, T] float16) exists for every conversation."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in conv_ids if not (cache_dir / f"{c}.npy").exists()]
    if not todo:
        return
    from .mimi import latents_from_tokens, load_mimi
    mimi = load_mimi(device)
    for i, cid in enumerate(todo):
        meta = manifests.get(cid)
        if meta is None:
            print(f"[skip] {cid}: not in any manifest")
            continue
        tok = np.load(Path(meta["_dir"]) / Path(meta["token_path"]).name)
        z = latents_from_tokens(tok, mimi, device).astype(np.float16)
        np.save(cache_dir / f"{cid}.npy", z)
        print(f"[cache {i + 1}/{len(todo)}] {cid}: latents {z.shape}")


class Store:
    """Per-conversation frame features x[cid] = [T, 2, D+1] float16 (latent + activity)
    and va[cid] = bool [2, T]."""

    def __init__(self, conv_ids, cache_dir: Path, va_dir: Path):
        self.x, self.va = {}, {}
        for cid in conv_ids:
            p = cache_dir / f"{cid}.npy"
            if not p.exists():
                continue
            z = np.load(p)                                          # [2, D, T]
            va = np.load(va_dir / f"{cid}.npy")                     # [2, T]
            T = min(z.shape[2], va.shape[1])
            f = np.concatenate([z[:, :, :T], va[:, None, :T].astype(np.float16)], axis=1)
            self.x[cid] = np.ascontiguousarray(f.transpose(2, 0, 1))   # [T, 2, D+1]
            self.va[cid] = va[:, :T].astype(bool)
        self.dim = 2 * next(iter(self.x.values())).shape[2] if self.x else 0

    def windows(self, items, win: int) -> np.ndarray:
        """items: list of (conv, end_frame, A). Returns [N, win, 2*(D+1)] float32, A first."""
        out = np.zeros((len(items), win, self.dim), np.float32)
        for i, (cid, f, A) in enumerate(items):
            x = self.x[cid]
            f = min(f, len(x) - 1)
            lo = max(0, f - win + 1)
            w = x[lo:f + 1][:, [A, 1 - A], :].reshape(f + 1 - lo, -1)
            out[i, win - len(w):] = w
        return out
