"""Linear probes on frozen features, with conversation-grouped model selection.

Protocol (no test peeking):
  * train/eval split is by conversation (the dissertation's tokens/ vs tokens_eval/).
  * regularisation C and, for multi-layer features, the layer are chosen by grouped
    K-fold CV on the TRAIN conversations only.
  * metrics on eval: ROC-AUC, balanced accuracy (threshold 0.5 with balanced class
    weights), positive-class F1, plus a conversation-level bootstrap CI for AUC.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ProbeResult:
    name: str
    n_train: int
    n_eval: int
    pos_rate_eval: float
    auc: float
    auc_lo: float
    auc_hi: float
    bal_acc: float
    f1_pos: float
    C: float
    layer: int | None = None
    cv_auc: float | None = None

    def row(self) -> str:
        layer = "" if self.layer is None else str(self.layer)
        return (f"| {self.name} | {layer} | {self.auc:.3f} [{self.auc_lo:.3f}, {self.auc_hi:.3f}] "
                f"| {self.bal_acc:.3f} | {self.f1_pos:.3f} | {self.n_train} / {self.n_eval} |")


HEADER = ("| Features | Layer | AUC [95% CI] | Bal. acc | F1 (pos) | n train / eval |\n"
          "|---|---|---|---|---|---|")


def _make_clf(C: float):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=3000))


def grouped_cv_auc(X, y, groups, C: float, folds: int = 5, seed: int = 0) -> float:
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    k = min(folds, len(np.unique(groups)))
    if k < 2:
        return float("nan")
    aucs = []
    for tr, va in GroupKFold(n_splits=k).split(X, y, groups):
        if len(np.unique(y[va])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        clf = _make_clf(C).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[va], clf.predict_proba(X[va])[:, 1]))
    return float(np.mean(aucs)) if aucs else float("nan")


def bootstrap_auc(y, p, groups, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI by resampling conversations (events within a conversation are correlated)."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.flatnonzero(groups == g) for g in ug}
    vals = []
    for _ in range(n):
        pick = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], p[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run_probe(name: str, Xtr, ytr, gtr, Xev, yev, gev,
              Cs=(0.001, 0.01, 0.1, 1.0), folds: int = 5, layer=None,
              n_boot: int = 1000) -> ProbeResult:
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
    cv = {C: grouped_cv_auc(Xtr, ytr, gtr, C, folds) for C in Cs}
    finite = {C: v for C, v in cv.items() if np.isfinite(v)}
    bestC = max(finite, key=finite.get) if finite else Cs[len(Cs) // 2]
    clf = _make_clf(bestC).fit(Xtr, ytr)
    p = clf.predict_proba(Xev)[:, 1]
    lo, hi = bootstrap_auc(yev, p, gev, n=n_boot)
    return ProbeResult(
        name=name, n_train=len(ytr), n_eval=len(yev), pos_rate_eval=float(yev.mean()),
        auc=float(roc_auc_score(yev, p)), auc_lo=lo, auc_hi=hi,
        bal_acc=float(balanced_accuracy_score(yev, p >= 0.5)),
        f1_pos=float(f1_score(yev, p >= 0.5)), C=float(bestC), layer=layer,
        cv_auc=finite.get(bestC))


def select_layer(Xtr3, ytr, gtr, C: float = 0.01, folds: int = 5) -> tuple[int, list[float]]:
    """Xtr3: [N, L, D]. Pick the layer with best grouped-CV AUC on train."""
    scores = [grouped_cv_auc(Xtr3[:, l, :], ytr, gtr, C, folds) for l in range(Xtr3.shape[1])]
    finite = [s if np.isfinite(s) else -1 for s in scores]
    return int(np.argmax(finite)), scores
