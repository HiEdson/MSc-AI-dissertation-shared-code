"""Step 2 — extract frozen features for every event, one encoder at a time.

    PYTHONPATH=src python scripts/turn/02_extract_features.py --encoder va --offsets 0,1,2
    PYTHONPATH=src python scripts/turn/02_extract_features.py --encoder moshi \
        --pairs-dirs pairs/,pairs_eval/ --offsets 0,1,2
    PYTHONPATH=src python scripts/turn/02_extract_features.py --encoder mimi \
        --manifests tokens/manifest.jsonl,tokens_eval/manifest.jsonl
    PYTHONPATH=src python scripts/turn/02_extract_features.py --encoder wavlm \
        --candor-root "/path/to/Candor dataset"
    PYTHONPATH=src python scripts/turn/02_extract_features.py --encoder prosody \
        --candor-root "/path/to/Candor dataset"
    PYTHONPATH=src python scripts/turn/02_extract_features.py --encoder eg2_text \
        --candor-root "/path/to/Candor dataset" --text-field prefix
    PYTHONPATH=src python scripts/turn/02_extract_features.py --encoder eg2_text \
        --candor-root "/path/to/Candor dataset" --text-field context --lag-s 0.3

Output: work/features/<tag>_off<k>/<conv>.npz with X (features) and ev_idx (line index
into work/events/<conv>.jsonl), plus _meta.json (shape, ms/event). <tag> is the encoder
name plus its variant, e.g. eg2_text_prefix, eg2_text_context_lag0.3.
Re-running skips conversations that are already done (use --overwrite to redo).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from turn_embed.candor_io import (load_audio, load_manifest, read_events,  # noqa: E402
                                  transcript_path)
from turn_embed.encoders import ENCODERS, ConvData, run_encoder  # noqa: E402
from turn_embed.text import read_utterances  # noqa: E402


def feature_tag(args) -> str:
    tag = args.encoder
    if args.encoder == "eg2_text":
        tag += f"_{args.text_field}"
        if args.lag_s:
            tag += f"_lag{args.lag_s:g}"
        if args.dim:
            tag += f"_d{args.dim}"
    return tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=sorted(ENCODERS))
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--offsets", default="0", help="comma list of frames after the anchor")
    ap.add_argument("--manifests", default="tokens/manifest.jsonl,tokens_eval/manifest.jsonl")
    ap.add_argument("--pairs-dirs", default="pairs/,pairs_eval/")
    ap.add_argument("--candor-root", type=Path, default=None)
    ap.add_argument("--turn-model", default="audiophile",
                    help="transcript used for text (audiophile = finest segmentation)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--text-field", choices=["prefix", "context"], default="prefix")
    ap.add_argument("--lag-s", type=float, default=0.0)
    ap.add_argument("--dim", type=int, default=None, help="Matryoshka truncation for eg2_*")
    ap.add_argument("--tasks", default="pause,overlap")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    _, needs = ENCODERS[args.encoder]
    if needs & {"audio", "text"} and args.candor_root is None:
        sys.exit(f"--encoder {args.encoder} needs --candor-root")
    offsets = [int(x) for x in args.offsets.split(",")]
    tasks = set(args.tasks.split(","))

    meta_by_conv = {}
    for m in args.manifests.split(","):
        if m and Path(m).exists():
            for cid, row in load_manifest(Path(m)).items():
                row["_manifest_dir"] = str(Path(m).parent)
                meta_by_conv[cid] = row
    pairs_dirs = [Path(p) for p in args.pairs_dirs.split(",") if p]

    tag = feature_tag(args)
    out_dirs = {k: args.work / "features" / f"{tag}_off{k}" for k in offsets}
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    kw = dict(device=args.device, dtype=args.dtype, text_field=args.text_field,
              lag_s=args.lag_s, dim=args.dim)
    if args.model_id:
        kw["model_id"] = args.model_id

    ev_files = sorted((args.work / "events").glob("*.jsonl"))
    if args.limit:
        ev_files = ev_files[: args.limit]
    timing = []
    for i, evf in enumerate(ev_files):
        cid = evf.stem
        if not args.overwrite and all((d / f"{cid}.npz").exists() for d in out_dirs.values()):
            continue
        events = [e for e in read_events(evf) if e["task"] in tasks]
        idx = np.array([j for j, e in enumerate(read_events(evf)) if e["task"] in tasks])
        if not events:
            continue
        meta = meta_by_conv.get(cid, {})
        conv = ConvData(conv_id=cid, meta=meta, va=np.load(args.work / "va" / f"{cid}.npy"))
        try:
            if "audio" in needs:
                conv.audio = load_audio(args.candor_root, cid, sr=16000)
            if "tokens" in needs:
                conv.tokens_path = Path(meta["_manifest_dir"]) / Path(meta["token_path"]).name
            if "pairs" in needs:
                cand = [p / f"{cid}.npz" for p in pairs_dirs if (p / f"{cid}.npz").exists()]
                if not cand:
                    raise FileNotFoundError(f"no {cid}.npz in {pairs_dirs}")
                conv.pairs_path = cand[0]
            if "text" in needs:
                conv.utts = read_utterances(transcript_path(args.candor_root, cid,
                                                            args.turn_model))
            for k in offsets:
                X, ms = run_encoder(args.encoder, events, conv, k, **kw)
                np.savez(out_dirs[k] / f"{cid}.npz", X=X, ev_idx=idx)
                timing.append(ms)
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {cid}: {type(e).__name__}: {e}")
            continue
        print(f"[{i + 1}/{len(ev_files)}] {cid}: {len(events)} events  X{tuple(X.shape)}  "
              f"{ms:.1f} ms/event (batched)")

    for k, d in out_dirs.items():
        (d / "_meta.json").write_text(json.dumps({
            "encoder": args.encoder, "tag": tag, "offset_frames": k,
            "offset_ms": 80 * k, "kwargs": {a: str(b) for a, b in kw.items()},
            "mean_ms_per_event_batched": float(np.mean(timing)) if timing else None,
        }, indent=2))


if __name__ == "__main__":
    main()
