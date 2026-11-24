"""Step 3 — linear probes: which frozen representation predicts turn-taking?

    # hold vs shift at pause onset (the "has the speaker finished?" question)
    PYTHONPATH=src python scripts/turn/03_run_probes.py --task pause \
        --sets va_off0 prosody_off0 moshi_off0 mimi_off0 wavlm_off0 \
               eg2_text_prefix_off0 eg2_text_context_off0 \
               moshi_off0+eg2_text_prefix_off0 wavlm_off0+eg2_text_prefix_off0

    # backchannel vs interruption at the other speaker's onset ("should I stop talking?")
    PYTHONPATH=src python scripts/turn/03_run_probes.py --task overlap --sets ...

A '+' joins feature sets by concatenation (a multi-layer set contributes the layer that
was best for it alone, chosen on train CV). Writes work/results/<task>.json and .md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from turn_embed.candor_io import read_events  # noqa: E402
from turn_embed.probe import HEADER, run_probe, select_layer  # noqa: E402

TASKS = {"pause": ("shift", "hold"), "overlap": ("interruption", "backchannel")}


def load_set(work: Path, tag: str, keys: dict) -> dict:
    """Map (conv, ev_idx) -> feature row for one feature set."""
    d = work / "features" / tag
    if not d.is_dir():
        sys.exit(f"missing feature set {d} — run 02_extract_features.py first")
    rows = {}
    for f in d.glob("*.npz"):
        z = np.load(f)
        for j, x in zip(z["ev_idx"], z["X"]):
            if (f.stem, int(j)) in keys:
                rows[(f.stem, int(j))] = x
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--task", choices=sorted(TASKS), default="pause")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--require-tx-agree", action="store_true",
                    help="keep only events whose label agrees with the transcript handoffs")
    ap.add_argument("--max-train", type=int, default=None, help="subsample train events")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pos, neg = TASKS[args.task]
    keys = {}
    for evf in sorted((args.work / "events").glob("*.jsonl")):
        for j, e in enumerate(read_events(evf)):
            if e["task"] != args.task or e["label"] not in (pos, neg):
                continue
            if args.require_tx_agree and e["tx_agree"] == 0:
                continue
            keys[(evf.stem, j)] = e
    print(f"[events] {len(keys)} {args.task} events ({pos} vs {neg})")

    cache = {}
    results = []
    best_layer = {}
    rng = np.random.default_rng(args.seed)
    for spec in args.sets:
        parts = spec.split("+")
        for p in parts:
            if p not in cache:
                cache[p] = load_set(args.work, p, keys)
        common = sorted(set.intersection(*[set(cache[p]) for p in parts]))
        if not common:
            print(f"[skip] {spec}: no events with all features"); continue
        split = np.array([keys[k]["split"] for k in common])
        y = np.array([keys[k]["label"] == pos for k in common], np.int64)
        g = np.array([k[0] for k in common])
        tr, ev = split == "train", split == "eval"
        if args.max_train and tr.sum() > args.max_train:
            keep = rng.choice(np.flatnonzero(tr), args.max_train, replace=False)
            tr = np.zeros_like(tr); tr[keep] = True
        if tr.sum() == 0 or ev.sum() == 0:
            print(f"[skip] {spec}: need both train and eval events"); continue

        blocks, layer_note = [], None
        for p in parts:
            X = np.stack([cache[p][k] for k in common]).astype(np.float32)
            if X.ndim == 3:
                if p not in best_layer:
                    l, scores = select_layer(X[tr], y[tr], g[tr])
                    best_layer[p] = l
                    print(f"[layer] {p}: best train-CV layer {l}  "
                          f"({', '.join(f'{s:.3f}' for s in scores)})")
                X = X[:, best_layer[p], :]
                layer_note = best_layer[p] if len(parts) == 1 else layer_note
            blocks.append(X)
        X = np.concatenate(blocks, axis=1)
        r = run_probe(spec, X[tr], y[tr], g[tr], X[ev], y[ev], g[ev],
                      layer=layer_note, n_boot=args.n_boot)
        results.append(r)
        print(r.row())

    out = args.work / "results"
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_txagree" if args.require_tx_agree else ""
    (out / f"{args.task}{suffix}.json").write_text(
        json.dumps([r.__dict__ for r in results], indent=2))
    md = [f"### {args.task}: {pos} (positive) vs {neg}{' — transcript-agreeing events' if suffix else ''}",
          "", HEADER] + [r.row() for r in results]
    (out / f"{args.task}{suffix}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
