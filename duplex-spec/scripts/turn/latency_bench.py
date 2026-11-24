"""Per-decision latency of each encoder in a STREAMING setting (one window at a time,
batch size 1) — the number that matters for a <200 ms turn-end decision.

    PYTHONPATH=src python scripts/turn/latency_bench.py --encoders wavlm,mimi_stream,eg2_text,eg2_audio \
        --device cuda --n 50
    PYTHONPATH=src python scripts/turn/latency_bench.py --encoders wavlm,eg2_text --device cpu

  wavlm        2 s window, one channel
  mimi_stream  one 80 ms frame through Mimi's streaming encoder (its real per-step cost)
  eg2_text     a ~30-word prefix
  eg2_audio    2 s window (EXPERIMENTAL input format, see encoders.encode_eg2_audio)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def bench(fn, n, warmup=5, sync=None):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append(1000 * (time.perf_counter() - t0))
    return {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", default="wavlm,mimi_stream,eg2_text")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", type=Path, default=Path("work/results/latency.json"))
    args = ap.parse_args()
    import torch
    sync = torch.cuda.synchronize if args.device.startswith("cuda") else None
    rng = np.random.default_rng(0)
    wav = (0.05 * rng.standard_normal(32000)).astype(np.float32)
    report = {"device": args.device}
    for enc in args.encoders.split(","):
        if enc == "wavlm":
            from transformers import WavLMModel
            m = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(args.device).eval()
            x = torch.from_numpy(wav)[None].to(args.device)
            def fn():
                with torch.no_grad():
                    m(x, output_hidden_states=True)
        elif enc == "mimi_stream":
            from moshi.models import loaders
            mimi = loaders.CheckpointInfo.from_hf_repo(loaders.DEFAULT_REPO).get_mimi(
                device=args.device)
            frame = torch.zeros(1, 1, 1920, device=args.device)
            ctx = mimi.streaming(1); ctx.__enter__()
            def fn():
                with torch.no_grad():
                    mimi.encode(frame)
        elif enc in ("eg2_text", "eg2_audio"):
            from turn_embed.encoders import _load_st
            m = _load_st("google/embeddinggemma-2", args.device, "float32")
            if enc == "eg2_text":
                txt = ["so i was thinking that we could maybe go to the park this weekend "
                       "if the weather is nice and then grab some food after that"]
                fn = lambda: m.encode(txt, show_progress_bar=False)  # noqa: E731
            else:
                inp = [{"audio": wav, "sampling_rate": 16000}]
                fn = lambda: m.encode(inp, show_progress_bar=False)  # noqa: E731
        else:
            print(f"[skip] unknown encoder {enc}"); continue
        try:
            report[enc] = bench(fn, args.n, sync=sync)
            print(f"{enc:12s} p50={report[enc]['p50_ms']:.1f} ms  p95={report[enc]['p95_ms']:.1f} ms")
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {enc}: {type(e).__name__}: {e}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
