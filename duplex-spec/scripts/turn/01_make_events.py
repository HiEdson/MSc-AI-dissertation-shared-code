"""Step 1 — voice activity + turn-taking events for every conversation in a manifest.

    PYTHONPATH=src python scripts/turn/01_make_events.py \
        --manifest tokens/manifest.jsonl --split train \
        --candor-root "/path/to/Candor dataset" \
        --handoff-labels handoff_labels/ --out work/

    PYTHONPATH=src python scripts/turn/01_make_events.py \
        --manifest tokens_eval/manifest.jsonl --split eval \
        --candor-root "/path/to/Candor dataset" \
        --handoff-labels handoff_labels_eval/ --out work/

--va-source energy (default) needs the CANDOR audio. Without it, use --va-source mimi:
it decodes the downloaded tokens/ back to audio with Mimi (GPU recommended) and runs the
same energy VAD. --va-source tokens (the dissertation's cb0 heuristic) is kept only for
comparison: it badly over-detects speech.

Writes work/va/<conv>.npy (bool [2,T]), work/events/<conv>.jsonl, and
work/events/_summary_<split>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from turn_embed.activity import energy_va, mimi_decode_va, smooth_va, token_va  # noqa: E402
from turn_embed.candor_io import load_audio, load_manifest  # noqa: E402
from turn_embed.events import EventConfig, extract_events, summarize  # noqa: E402


def resolve(p: str, manifest: Path) -> Path:
    """token_path in the manifest is relative to the repo (e.g. tokens/<id>.npy)."""
    q = Path(p)
    if q.exists():
        return q
    alt = manifest.parent / q.name
    return alt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--split", required=True, help="train | eval (stored on every event)")
    ap.add_argument("--candor-root", type=Path, default=None)
    ap.add_argument("--va-source", choices=["energy", "mimi", "tokens"], default="energy")
    ap.add_argument("--device", default="cuda", help="for --va-source mimi")
    ap.add_argument("--margin-db", type=float, default=15.0)
    ap.add_argument("--handoff-labels", type=Path, default=None,
                    help="dissertation transcript handoff labels dir (optional)")
    ap.add_argument("--out", type=Path, default=Path("work"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.va_source == "energy" and args.candor_root is None:
        sys.exit("--va-source energy needs --candor-root (or use --va-source mimi)")
    mimi = None
    if args.va_source == "mimi":
        from moshi.models import loaders
        mimi = loaders.CheckpointInfo.from_hf_repo(loaders.DEFAULT_REPO).get_mimi(
            device=args.device)
    cfg = EventConfig()
    (args.out / "va").mkdir(parents=True, exist_ok=True)
    (args.out / "events").mkdir(parents=True, exist_ok=True)
    convs = load_manifest(args.manifest)
    items = list(convs.items())[: args.limit] if args.limit else list(convs.items())
    all_events = []
    for i, (cid, meta) in enumerate(items):
        try:
            if args.va_source == "energy":
                va = energy_va(load_audio(args.candor_root, cid, sr=16000), 16000,
                               margin_db=args.margin_db)
            elif args.va_source == "mimi":
                va = mimi_decode_va(np.load(resolve(meta["token_path"], args.manifest)),
                                    mimi, device=args.device, margin_db=args.margin_db)
            else:
                va = token_va(np.load(resolve(meta["token_path"], args.manifest)))
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {cid}: {type(e).__name__}: {e}")
            continue
        va = smooth_va(va)
        np.save(args.out / "va" / f"{cid}.npy", va)
        if va.mean() > 0.7:
            print(f"[warn] {cid}: speech detected in {va.mean():.0%} of frames per channel — "
                  f"the VAD is probably over-detecting (raise --margin-db, or use another --va-source)")
        ho = tk = None
        if args.handoff_labels is not None:
            lab = args.handoff_labels / f"{cid}.npz"
            if lab.exists():
                d = np.load(lab)
                ho, tk = d["handoff_frames"], d["taker_channel"]
        evs = extract_events(va, cfg, cid, ho, tk)
        for e in evs:
            e.split = args.split
        with (args.out / "events" / f"{cid}.jsonl").open("w") as f:
            for e in evs:
                f.write(json.dumps(e.to_dict()) + "\n")
        all_events += evs
        s = summarize(evs)
        print(f"[{i + 1}/{len(items)}] {cid}: T={va.shape[1]} "
              f"speech L={va[0].mean():.2f} R={va[1].mean():.2f}  {s['counts']}  "
              f"tx_agree={s['tx_agree_rate']}")
    summ = summarize(all_events)
    summ["config"] = cfg.__dict__
    summ["va_source"] = args.va_source
    (args.out / "events" / f"_summary_{args.split}.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
