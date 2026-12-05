"""Loading Mimi and turning cached tokens into latents."""
from __future__ import annotations

import numpy as np

_CACHE: dict = {}


def load_mimi(device: str = "cuda", num_codebooks: int = 8):
    """Load only the Mimi codec weights (~400 MB), not the full Moshi 7B checkpoint.

    Falls back to CheckpointInfo (which downloads the whole repo) on older moshi versions.
    """
    key = (device, num_codebooks)
    if key in _CACHE:
        return _CACHE[key]
    from moshi.models import loaders
    try:
        from huggingface_hub import hf_hub_download
        weight = hf_hub_download(loaders.DEFAULT_REPO, loaders.MIMI_NAME)
        mimi = loaders.get_mimi(weight, device=device)
    except (AttributeError, TypeError):
        mimi = loaders.CheckpointInfo.from_hf_repo(loaders.DEFAULT_REPO).get_mimi(device=device)
    if hasattr(mimi, "set_num_codebooks"):
        mimi.set_num_codebooks(num_codebooks)
    mimi.eval()
    _CACHE[key] = mimi
    return mimi


def latents_from_tokens(tokens: np.ndarray, mimi, device: str = "cuda") -> np.ndarray:
    """[2, Q, T] Mimi codes -> [2, D, T] dequantised latents (D = 512), float32."""
    import torch
    out = []
    with torch.no_grad():
        for ch in range(tokens.shape[0]):
            codes = torch.from_numpy(tokens[ch][None]).long().to(device)
            dec = getattr(mimi, "decode_latent", None)
            z = dec(codes) if dec is not None else mimi.quantizer.decode(codes)
            out.append(z[0].float().cpu().numpy())
    return np.stack(out)
