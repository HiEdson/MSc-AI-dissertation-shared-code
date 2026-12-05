"""Step 5 — VAP-style model: predict both speakers' voice activity over the next 2 s at
EVERY frame, from frozen Mimi latents + voice activity; then read turn-taking decisions
off the predictions.

Why: steps 3-4 learn from ~12k labelled moments only. Here every 80 ms frame is a
training example (~1M frames), and the model becomes a streaming detector that outputs
a prediction every frame — what a full-duplex system actually needs.

    PYTHONPATH=src python scripts/turn/05_vap.py                      # train + evaluate
    PYTHONPATH=src python scripts/turn/05_vap.py --seeds 0,1,2        # seed ensemble
    PYTHONPATH=src python scripts/turn/05_vap.py --eval-only          # re-score saved models

Model: LayerNorm -> Linear -> causal GRU (2 x 256) -> 256-way softmax over future states
(turn_embed/vap.py: 4 bins x 2 speakers over 0-2 s). Trained on random 20 s chunks of the
TRAIN conversations (channel swap augmentation, first 2 s of each chunk not scored), early
stopping on held-out train conversations. At test time it runs causally over each whole
conversation.

Readouts on the step-1 events (eval conversations), at decision offsets 0/80/160 ms:
  zero-shot 'now'     P(B dominates 0-640 ms)   — no event labels used at all
  zero-shot 'future'  P(B dominates 640-2000 ms)
  probe               logistic regression on the predicted 256-state distribution,
                      fitted on TRAIN events (same protocol as step 3)

Outputs: work/vap/vap_seed<k>.pt, work/results/vap.md / .json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from turn_embed.candor_io import read_events  # noqa: E402
from turn_embed.probe import bootstrap_auc, run_probe  # noqa: E402
from turn_embed.seqdata import (Store, cache_latents, default_cache_dir,  # noqa: E402
                                load_manifests)
from turn_embed.vap import HORIZON, N_STATES, SWAP, encode_states, event_scores  # noqa: E402

TASKS = {"pause": ("shift", "hold"), "overlap": ("interruption", "backchannel")}


def build_model(in_dim, hidden, layers, dropout):
    import torch.nn as nn

    class VAP(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(dropout),
                                     nn.Linear(in_dim, hidden), nn.GELU())
            self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
            self.out = nn.Linear(hidden, N_STATES)

        def forward(self, x, h=None):              # x [B, L, in_dim]
            y, h = self.gru(self.inp(x), h)
            return self.out(y), h
    return VAP()


def flat(x):
    """[L, 2, D+1] -> [L, 2*(D+1)] in channel order (ch0, ch1)."""
    return x.reshape(x.shape[0], -1)


def run_full(model, x, device, chunk=2000):
    """Causal pass over a whole conversation, carrying the GRU state. Returns probs [T, 256]."""
    import torch
    model.eval()
    out, h = [], None
    with torch.no_grad():
        for s in range(0, len(x), chunk):
            xb = torch.from_numpy(flat(x[s:s + chunk]).astype(np.float32))[None].to(device)
            logits, h = model(xb, h)
            out.append(torch.softmax(logits[0].float(), -1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def train_one(store, labels, train_convs, val_convs, args, seed, log):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(store.dim, args.hidden, args.layers, args.dropout).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    lossf = torch.nn.CrossEntropyLoss(ignore_index=-1)
    lens = np.array([len(store.x[c]) - args.chunk for c in train_convs], np.float64)
    probs_conv = np.clip(lens, 1, None) / np.clip(lens, 1, None).sum()
    total = sum(len(store.x[c]) for c in train_convs)
    steps = max(1, total // (args.chunk * args.batch))
    best, best_state, bad = np.inf, None, 0
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        tr_loss = []
        for _ in range(steps):
            xb = np.zeros((args.batch, args.chunk, store.dim), np.float32)
            yb = np.full((args.batch, args.chunk), -1, np.int64)
            for i in range(args.batch):
                c = train_convs[rng.choice(len(train_convs), p=probs_conv)]
                x, lab = store.x[c], labels[c]
                s = int(rng.integers(0, max(1, len(x) - args.chunk)))
                xc, yc = x[s:s + args.chunk], lab[s:s + args.chunk].copy()
                if rng.random() < 0.5:                      # swap speakers
                    xc = xc[:, ::-1, :]
                    yc = np.where(yc >= 0, SWAP[np.clip(yc, 0, None)], -1)
                yc[: args.burn_in] = -1                     # cold GRU state: don't score
                xb[i, : len(xc)] = flat(xc)
                yb[i, : len(yc)] = yc
            logits, _ = model(torch.from_numpy(xb).to(args.device))
            loss = lossf(logits.reshape(-1, N_STATES), torch.from_numpy(yb).to(args.device).reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss.append(loss.item())
        # validation: causal pass over whole held-out conversations
        ce, n = 0.0, 0
        for c in val_convs:
            p = run_full(model, store.x[c], args.device)
            lab = labels[c]
            ok = lab >= 0
            ce += -np.log(p[ok, lab[ok]] + 1e-9).sum(); n += ok.sum()
        val_ce = ce / max(n, 1)
        log(f"  seed {seed} epoch {ep + 1:2d}: train CE {np.mean(tr_loss):.3f}  val CE {val_ce:.3f}  "
            f"({time.time() - t0:.0f}s)")
        if val_ce < best - 1e-4:
            best, bad = val_ce, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return model, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--manifests", default="tokens/manifest.jsonl,tokens_eval/manifest.jsonl")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--offsets", default="0,1,2")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--chunk", type=int, default=250, help="training chunk, frames (20 s)")
    ap.add_argument("--burn-in", type=int, default=25, help="unscored frames per chunk")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    import torch
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    vap_dir = args.work / "vap"
    vap_dir.mkdir(parents=True, exist_ok=True)
    logf = (vap_dir / "train.log").open("a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()

    events, split_of = {}, {}
    for evf in sorted((args.work / "events").glob("*.jsonl")):
        evs = read_events(evf)
        if evs:
            events[evf.stem] = evs
            split_of[evf.stem] = evs[0]["split"]
    conv_ids = sorted(events)
    cache_dir = args.cache_dir or default_cache_dir(args.work)
    cache_latents(conv_ids, load_manifests(args.manifests), cache_dir, args.device)
    store = Store(conv_ids, cache_dir, args.work / "va")
    labels = {c: encode_states(store.va[c]) for c in store.x}
    train_all = sorted(c for c in store.x if split_of[c] == "train")
    eval_convs = sorted(c for c in store.x if split_of[c] == "eval")
    rng = np.random.default_rng(1234)
    val_convs = sorted(rng.choice(train_all, max(1, round(args.val_frac * len(train_all))),
                                  replace=False))
    train_convs = [c for c in train_all if c not in val_convs]
    log(f"[data] {len(train_convs)} train / {len(val_convs)} val / {len(eval_convs)} eval "
        f"conversations; {sum(len(store.x[c]) for c in train_convs)} training frames; "
        f"frame dim {store.dim}; horizon {HORIZON} frames")

    seeds = [int(s) for s in args.seeds.split(",")]
    models = []
    for seed in seeds:
        ck = vap_dir / f"vap_seed{seed}.pt"
        model = build_model(store.dim, args.hidden, args.layers, args.dropout).to(args.device)
        if args.eval_only or ck.exists():
            model.load_state_dict(torch.load(ck, map_location=args.device))
            log(f"[load] {ck}")
        else:
            log(f"[train] seed {seed}")
            model, val_ce = train_one(store, labels, train_convs, val_convs, args, seed, log)
            torch.save(model.state_dict(), ck)
            log(f"[saved] {ck}  best val CE {val_ce:.3f}")
        models.append(model)

    # per-frame predictions for every conversation (seed ensemble = mean of distributions)
    probs = {}
    frame_ce, frame_acc, frame_n = 0.0, 0, 0
    for c in store.x:
        probs[c] = np.mean([run_full(m, store.x[c], args.device) for m in models], axis=0)
        if c in eval_convs:
            lab = labels[c]; ok = lab >= 0
            frame_ce += -np.log(probs[c][ok, lab[ok]] + 1e-9).sum()
            frame_acc += (probs[c][ok].argmax(1) == lab[ok]).sum(); frame_n += ok.sum()
    log(f"[frames] eval next-2s state CE {frame_ce / frame_n:.3f}, top-1 acc {frame_acc / frame_n:.3f}")

    results = []
    for task, (pos, neg) in TASKS.items():
        for off in [int(o) for o in args.offsets.split(",")]:
            rows = {"train": [], "eval": []}
            for c in store.x:
                T = len(probs[c])
                for e in events[c]:
                    if e["task"] == task and e["label"] in (pos, neg):
                        f = min(int(e["frame"]) + off, T - 1)
                        rows[split_of[c]].append((c, probs[c][f], int(e["speaker"]),
                                                  int(e["label"] == pos)))
            if not rows["train"] or not rows["eval"]:
                log(f"[skip] {task}: no train or eval events"); continue
            data = {}
            for sp, rs in rows.items():
                P = np.stack([r[1] for r in rs]); spk = np.array([r[2] for r in rs])
                y = np.array([r[3] for r in rs]); g = np.array([r[0] for r in rs])
                Pr = P.copy(); Pr[spk == 1] = Pr[spk == 1][:, SWAP]     # role-normalise: A = ch0
                data[sp] = (P, spk, y, g, Pr)
            P, spk, y, g, Pr = data["eval"]
            sc = event_scores(P, spk)
            for name in ("now", "future"):
                lo, hi = bootstrap_auc(y, sc[name], g, n=args.n_boot)
                results.append(dict(task=task, offset=off, readout=f"zero-shot {name}",
                                    auc=float(roc_auc_score(y, sc[name])), auc_lo=lo, auc_hi=hi,
                                    bal_acc=float(balanced_accuracy_score(y, sc[name] >= 0.5)),
                                    n_eval=len(y)))
            Ptr, _, ytr, gtr, Prtr = data["train"]
            r = run_probe("probe", np.log(Prtr + 1e-6), ytr, gtr, np.log(Pr + 1e-6), y, g,
                          n_boot=args.n_boot)
            results.append(dict(task=task, offset=off, readout="probe on 256-state dist.",
                                auc=r.auc, auc_lo=r.auc_lo, auc_hi=r.auc_hi, bal_acc=r.bal_acc,
                                n_eval=len(y)))
            for rr in results[-3:]:
                log(f"[{task} +{80 * off}ms] {rr['readout']:26s} AUC {rr['auc']:.3f} "
                    f"[{rr['auc_lo']:.3f}, {rr['auc_hi']:.3f}]  bal.acc {rr['bal_acc']:.3f}")

    out = args.work / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "vap.json").write_text(json.dumps(results, indent=2))
    md = [f"### VAP-style model (GRU over frozen Mimi latents + VA, seeds {args.seeds})", "",
          f"Eval frames: next-2 s state CE {frame_ce / frame_n:.3f}, top-1 accuracy {frame_acc / frame_n:.3f}", "",
          "| Task | Decision offset | Readout | AUC [95% CI] | Bal. acc | n eval |",
          "|---|---|---|---|---|---|"]
    for r in results:
        md.append(f"| {r['task']} | +{80 * r['offset']} ms | {r['readout']} | {r['auc']:.3f} "
                  f"[{r['auc_lo']:.3f}, {r['auc_hi']:.3f}] | {r['bal_acc']:.3f} | {r['n_eval']} |")
    (out / "vap.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
