"""Step 4 — a small model that looks at TIME: GRU over the last W frames of frozen Mimi
latents (both speakers) + voice activity, trained per task.

The linear probe in step 3 sees one moment (current frame + a 1 s average). Here the
model reads the frame sequence, so it can pick up trajectories (pitch falling, slowing
down, energy fading, the listener starting to breathe). Mimi stays frozen; only the GRU
(~0.2M parameters) is trained.

    # compare window lengths: 1 frame (no time) vs 1 s vs 2 s vs 4 s
    PYTHONPATH=src python scripts/turn/04_sequence_model.py --task pause   --wins 1,12,25,50
    PYTHONPATH=src python scripts/turn/04_sequence_model.py --task overlap --wins 1,12,25,50

    # latency curve: decide 0 / 80 / 160 ms after the anchor
    PYTHONPATH=src python scripts/turn/04_sequence_model.py --task pause --wins 25 --offsets 0,1,2

Protocol: same events and train/eval conversations as step 3. 15% of the TRAIN
conversations are held out for early stopping; eval conversations are never touched
until the final score. Each setting is trained with several seeds; the table reports
the AUC of the seed-averaged prediction (with a conversation-bootstrap CI) and the
mean +- std of the single-seed AUCs.

Mimi latents are computed once from tokens/ and cached (--cache-dir, default
/content/mimi_cache on Colab, else work/mimi_cache). Outputs:
work/results/seq_<task>.md / .json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from turn_embed.candor_io import load_manifest, read_events  # noqa: E402
from turn_embed.probe import bootstrap_auc  # noqa: E402

TASKS = {"pause": ("shift", "hold"), "overlap": ("interruption", "backchannel")}


# ------------------------------------------------------------------ data
def cache_latents(conv_ids, manifests, cache_dir: Path, device: str):
    """Make sure cache_dir/<conv>.npy ([2, 512, T] float16) exists for every conversation."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in conv_ids if not (cache_dir / f"{c}.npy").exists()]
    if not todo:
        return
    from turn_embed.mimi import latents_from_tokens, load_mimi
    mimi = load_mimi(device)
    for i, cid in enumerate(todo):
        meta = manifests.get(cid)
        if meta is None:
            print(f"[skip] {cid}: not in any manifest"); continue
        tok = np.load(Path(meta["_dir"]) / Path(meta["token_path"]).name)
        z = latents_from_tokens(tok, mimi, device).astype(np.float16)
        np.save(cache_dir / f"{cid}.npy", z)
        print(f"[cache {i + 1}/{len(todo)}] {cid}: latents {z.shape}")


class Store:
    """Per-conversation frame features [T, 2, D+1] (latent + activity), role-ordered on read."""

    def __init__(self, conv_ids, cache_dir: Path, va_dir: Path):
        self.x = {}
        for cid in conv_ids:
            p = cache_dir / f"{cid}.npy"
            if not p.exists():
                continue
            z = np.load(p)                                         # [2, D, T] f16
            va = np.load(va_dir / f"{cid}.npy").astype(np.float16)  # [2, T]
            T = min(z.shape[2], va.shape[1])
            f = np.concatenate([z[:, :, :T], va[:, None, :T]], axis=1)   # [2, D+1, T]
            self.x[cid] = np.ascontiguousarray(f.transpose(2, 0, 1))     # [T, 2, D+1]
        self.dim = 2 * next(iter(self.x.values())).shape[2] if self.x else 0

    def windows(self, items, win: int) -> np.ndarray:
        """items: list of (conv, end_frame, A). Returns [N, win, 2*(D+1)] float32, zero-padded."""
        out = np.zeros((len(items), win, self.dim), np.float32)
        for i, (cid, f, A) in enumerate(items):
            x = self.x[cid]
            f = min(f, len(x) - 1)
            lo = max(0, f - win + 1)
            w = x[lo:f + 1][:, [A, 1 - A], :].reshape(f + 1 - lo, -1)   # A first, then B
            out[i, win - len(w):] = w
        return out


# ------------------------------------------------------------------ model
def build_model(in_dim, hidden, layers, dropout):
    import torch.nn as nn

    class SeqHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(in_dim)
            self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, hidden), nn.GELU())
            self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
            self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, x):                         # x [B, W, in_dim]
            h, _ = self.gru(self.proj(self.norm(x)))
            return self.out(h[:, -1]).squeeze(-1)     # logit at the decision frame
    return SeqHead()


def predict(model, store, items, win, device, batch=512):
    import torch
    model.eval()
    ps = []
    with torch.no_grad():
        for s in range(0, len(items), batch):
            x = torch.from_numpy(store.windows(items[s:s + batch], win)).to(device)
            ps.append(torch.sigmoid(model(x)).cpu().numpy())
    return np.concatenate(ps) if ps else np.zeros(0)


def train_one(store, tr, ytr, va, yva, win, args, seed):
    import torch
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model(store.dim, args.hidden, args.layers, args.dropout).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    pos_w = torch.tensor((1 - ytr.mean()) / max(ytr.mean(), 1e-6), device=args.device)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    rng = np.random.default_rng(seed)
    best, best_state, bad = -1.0, None, 0
    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(len(tr))
        for s in range(0, len(order), args.batch):
            idx = order[s:s + args.batch]
            x = torch.from_numpy(store.windows([tr[i] for i in idx], win)).to(args.device)
            y = torch.from_numpy(ytr[idx].astype(np.float32)).to(args.device)
            loss = lossf(model(x), y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        auc = roc_auc_score(yva, predict(model, store, va, win, args.device))
        if auc > best + 1e-4:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, best, ep + 1


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--task", choices=sorted(TASKS), default="pause")
    ap.add_argument("--wins", default="1,12,25,50", help="window lengths in 80 ms frames")
    ap.add_argument("--offsets", default="0")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--manifests", default="tokens/manifest.jsonl,tokens_eval/manifest.jsonl")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--require-tx-agree", action="store_true")
    args = ap.parse_args()
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    cache_dir = args.cache_dir or (Path("/content/mimi_cache") if Path("/content").is_dir()
                                   else args.work / "mimi_cache")
    pos, neg = TASKS[args.task]
    events = []                                           # (conv, frame, A, label, split)
    for evf in sorted((args.work / "events").glob("*.jsonl")):
        for e in read_events(evf):
            if e["task"] == args.task and e["label"] in (pos, neg):
                if args.require_tx_agree and e["tx_agree"] == 0:
                    continue
                events.append((evf.stem, int(e["frame"]), int(e["speaker"]),
                               int(e["label"] == pos), e["split"]))
    conv_ids = sorted({e[0] for e in events})
    manifests = {}
    for m in args.manifests.split(","):
        if m and Path(m).exists():
            for cid, row in load_manifest(Path(m)).items():
                row["_dir"] = str(Path(m).parent)
                manifests[cid] = row
    cache_latents(conv_ids, manifests, cache_dir, args.device)
    store = Store(conv_ids, cache_dir, args.work / "va")
    events = [e for e in events if e[0] in store.x]
    print(f"[data] {len(events)} {args.task} events from {len(store.x)} conversations, "
          f"frame dim {store.dim}")

    train_convs = sorted({e[0] for e in events if e[4] == "train"})
    rng = np.random.default_rng(1234)
    n_val = max(1, int(round(args.val_frac * len(train_convs))))
    val_convs = set(rng.choice(train_convs, n_val, replace=False))

    results = []
    for off in [int(o) for o in args.offsets.split(",")]:
        def split(sel):
            ev = [e for e in events if sel(e)]
            return [(e[0], e[1] + off, e[2]) for e in ev], np.array([e[3] for e in ev]), \
                   np.array([e[0] for e in ev])
        tr, ytr, _ = split(lambda e: e[4] == "train" and e[0] not in val_convs)
        va, yva, _ = split(lambda e: e[4] == "train" and e[0] in val_convs)
        ev, yev, gev = split(lambda e: e[4] == "eval")
        for win in [int(w) for w in args.wins.split(",")]:
            t0 = time.time()
            preds, seed_aucs, notes = [], [], []
            for seed in [int(s) for s in args.seeds.split(",")]:
                model, vauc, ep = train_one(store, tr, ytr, va, yva, win, args, seed)
                p = predict(model, store, ev, win, args.device)
                preds.append(p); seed_aucs.append(roc_auc_score(yev, p))
                notes.append(f"seed{seed}: val {vauc:.3f} eval {seed_aucs[-1]:.3f} ({ep} ep)")
            p = np.mean(preds, axis=0)
            lo, hi = bootstrap_auc(yev, p, gev, n=args.n_boot)
            # balanced accuracy at 0.5: training used pos_weight, so 0.5 is the balanced point
            r = dict(task=args.task, offset=off, win=win, win_ms=80 * win,
                     auc=float(roc_auc_score(yev, p)), auc_lo=lo, auc_hi=hi,
                     seed_auc_mean=float(np.mean(seed_aucs)), seed_auc_std=float(np.std(seed_aucs)),
                     bal_acc=float(balanced_accuracy_score(yev, p >= 0.5)),
                     n_train=len(tr), n_val=len(va), n_eval=len(ev), minutes=(time.time() - t0) / 60)
            results.append(r)
            print(f"[off {off} win {win:3d}] AUC {r['auc']:.3f} [{lo:.3f}, {hi:.3f}]  "
                  f"seeds {r['seed_auc_mean']:.3f}±{r['seed_auc_std']:.3f}  "
                  f"bal.acc {r['bal_acc']:.3f}  ({r['minutes']:.1f} min)  | " + "; ".join(notes))

    out = args.work / "results"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"seq_{args.task}" + ("_txagree" if args.require_tx_agree else "")
    (out / f"{tag}.json").write_text(json.dumps(results, indent=2))
    md = [f"### {args.task}: {pos} vs {neg} — GRU over frozen Mimi latents + VA", "",
          "| Decision offset | Window | AUC [95% CI] (seed ensemble) | AUC per seed | Bal. acc | n train / val / eval |",
          "|---|---|---|---|---|---|"]
    for r in results:
        md.append(f"| +{80 * r['offset']} ms | {r['win_ms']} ms | {r['auc']:.3f} [{r['auc_lo']:.3f}, "
                  f"{r['auc_hi']:.3f}] | {r['seed_auc_mean']:.3f} ± {r['seed_auc_std']:.3f} | "
                  f"{r['bal_acc']:.3f} | {r['n_train']} / {r['n_val']} / {r['n_eval']} |")
    (out / f"{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
