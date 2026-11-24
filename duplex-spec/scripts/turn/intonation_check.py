"""Does an encoder hear intonation? (Run this before trusting an embedding for tone.)

Record or synthesise pairs with the SAME words and DIFFERENT melody, named
    <dir>/<name>_fall.wav    ("I went to the store."   falling, finished)
    <dir>/<name>_rise.wav    ("I went to the store..." rising / trailing, continuing)
Five or more pairs is enough to see the effect.

For each encoder we embed whole clips (last 2 s) and report
    d_within  = mean cosine distance between fall/rise of the SAME sentence
    d_across  = mean cosine distance between DIFFERENT sentences with the same melody
    ratio     = d_within / d_across
A ratio near 0 means the encoder barely hears intonation (it embeds the words); a ratio
near or above 1 means melody moves the embedding as much as changing the words.

    PYTHONPATH=src python scripts/turn/intonation_check.py --dir intonation_pairs/ \
        --encoders wavlm,mimi,eg2_audio --device cuda
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def load(path, sr):
    import librosa
    x, _ = librosa.load(str(path), sr=sr, mono=True)
    n = 2 * sr
    x = x[-n:]
    return np.concatenate([np.zeros(n - len(x), np.float32), x]).astype(np.float32)


def embed(name, wavs16, device, layer):
    import torch
    if name == "wavlm":
        from transformers import AutoFeatureExtractor, WavLMModel
        fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
        m = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device).eval()
        with torch.no_grad():
            hs = m(fe(wavs16, sampling_rate=16000, return_tensors="pt")["input_values"]
                   .to(device), output_hidden_states=True).hidden_states
        return hs[layer][:, -20:].mean(1).float().cpu().numpy()
    if name == "mimi":
        import librosa
        from moshi.models import loaders
        mimi = loaders.CheckpointInfo.from_hf_repo(loaders.DEFAULT_REPO).get_mimi(device=device)
        out = []
        with torch.no_grad():
            for w in wavs16:
                w24 = librosa.resample(w, orig_sr=16000, target_sr=24000)
                codes = mimi.encode(torch.from_numpy(w24).to(device)[None, None])
                z = mimi.decode_latent(codes)[0]                 # [D, T]
                out.append(z[:, -12:].mean(1).float().cpu().numpy())
        return np.stack(out)
    if name == "eg2_audio":
        from turn_embed.encoders import _load_st
        m = _load_st("google/embeddinggemma-2", device, "float32")
        return m.encode([{"audio": w, "sampling_rate": 16000} for w in wavs16],
                        convert_to_numpy=True, normalize_embeddings=True)
    raise ValueError(name)


def cosdist(a, b):
    return 1 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--encoders", default="wavlm,mimi")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--wavlm-layer", type=int, default=6)
    args = ap.parse_args()
    names = sorted(p.name[:-9] for p in args.dir.glob("*_fall.wav")
                   if (args.dir / f"{p.name[:-9]}_rise.wav").exists())
    if len(names) < 2:
        sys.exit("need >= 2 <name>_fall.wav / <name>_rise.wav pairs")
    fall = [load(args.dir / f"{n}_fall.wav", 16000) for n in names]
    rise = [load(args.dir / f"{n}_rise.wav", 16000) for n in names]
    report = {}
    for enc in args.encoders.split(","):
        E = embed(enc, fall + rise, args.device, args.wavlm_layer)
        F, R = E[: len(names)], E[len(names):]
        within = np.mean([cosdist(F[i], R[i]) for i in range(len(names))])
        across = np.mean([cosdist(X[i], X[j]) for X in (F, R)
                          for i, j in itertools.combinations(range(len(names)), 2)])
        report[enc] = {"d_within": within, "d_across": across, "ratio": within / across}
        print(f"{enc:10s} d_within={within:.4f}  d_across={across:.4f}  ratio={within / across:.3f}")
    (args.dir / "intonation_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
