"""Turn-taking events from two-channel voice activity (VAP-style definitions).

All times are in 80 ms frames. `A` = the speaker who held the floor, `B` = the other.

Task "pause"  — anchored at the first frame of mutual silence after A spoke alone.
    hold     A speaks next.
    shift    B speaks next and keeps going (>= min_shift frames, or resumes after a short
             burst without A coming back).
    hold_bc  B makes only a short sound in the pause, then A continues (a backchannel
             inside the pause). Kept separate; the probe ignores it by default.

Task "overlap" — anchored at B's speech onset while A is talking (the question a
full-duplex system faces while it is speaking: do I stop?).
    backchannel   B's burst is short (<= max_bc) and A keeps talking.
    interruption  B keeps going (>= min_shift) and A stops within yield_win.
    (anything else — e.g. a long overlap A talks through — is not emitted.)

Decision time: features for an event are computed from context ending at
`frame + offset` (inclusive), e.g. offset 0 = the first frame of silence / of B's speech.

Optional agreement with the dissertation's transcript-based handoff labels
(candor_handoffs.py, backbiter turn model) is recorded per event as `tx_agree`.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np

from .activity import segments


@dataclass
class EventConfig:
    min_pause: int = 3          # 240 ms: shortest mutual silence counted as a pause
    max_pause: int = 38         # ~3 s: longer gaps are dropped (lapses, not turn-taking)
    pre_solo: int = 6           # B must be silent for the 480 ms before the pause
    prior_win: int = 25         # A must have spoken >= prior_active frames in the last 2 s
    prior_active: int = 10      # 800 ms
    min_shift: int = 12         # B must speak ~1 s for a shift / interruption
    max_bc: int = 12            # backchannel bursts are <= ~1 s
    bc_resume: int = 6          # A must resume within 480 ms after a backchannel
    yield_win: int = 12         # interruption: A stops within ~1 s of B's onset
    tx_tol: int = 4             # +-320 ms tolerance when matching transcript handoffs


@dataclass
class Event:
    conv_id: str
    task: str            # "pause" | "overlap"
    label: str           # hold | shift | hold_bc | backchannel | interruption
    frame: int           # anchor frame (pause onset, or B's onset)
    speaker: int         # channel of A (floor holder)
    other: int           # channel of B
    gap: int = -1        # pause length in frames (pause task)
    b_len: int = -1      # length of B's first segment in frames
    tx_agree: int = -1   # 1 agree / 0 disagree with transcript handoffs, -1 unknown
    split: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _next_active(any_va: np.ndarray) -> np.ndarray:
    """nxt[t] = first frame >= t where any channel is active, or T if none."""
    T = len(any_va)
    nxt = np.full(T + 1, T, np.int64)
    for t in range(T - 1, -1, -1):
        nxt[t] = t if any_va[t] else nxt[t + 1]
    return nxt


def _run_end(x: np.ndarray, s: int) -> int:
    """End (exclusive) of the active run of x starting at s."""
    e = s
    while e < len(x) and x[e]:
        e += 1
    return e


def pause_events(va: np.ndarray, cfg: EventConfig, conv_id: str = "") -> list[Event]:
    T = va.shape[1]
    any_va = va[0] | va[1]
    nxt = _next_active(any_va)
    out: list[Event] = []
    for t in range(1, T):
        for A in (0, 1):
            B = 1 - A
            if not (va[A, t - 1] and not va[A, t] and not va[B, t]):
                continue
            lo = max(0, t - cfg.pre_solo)
            if va[B, lo:t].any():
                continue
            if va[A, max(0, t - cfg.prior_win):t].sum() < cfg.prior_active:
                continue
            t2 = int(nxt[t])
            if t2 >= T:
                continue
            gap = t2 - t
            if gap < cfg.min_pause or gap > cfg.max_pause:
                continue
            a_on, b_on = bool(va[A, t2]), bool(va[B, t2])
            if a_on and b_on:
                continue                      # simultaneous start: ambiguous
            if a_on:
                out.append(Event(conv_id, "pause", "hold", t, A, B, gap=gap))
                continue
            b_end = _run_end(va[B], t2)
            b_len = b_end - t2
            if b_len >= cfg.min_shift:
                out.append(Event(conv_id, "pause", "shift", t, A, B, gap=gap, b_len=b_len))
                continue
            t3 = int(nxt[b_end]) if b_end < T else T
            if t3 >= T or (va[A, t3] and va[B, t3]):
                continue
            label = "hold_bc" if va[A, t3] else "shift"
            out.append(Event(conv_id, "pause", label, t, A, B, gap=gap, b_len=b_len))
    return out


def overlap_events(va: np.ndarray, cfg: EventConfig, conv_id: str = "") -> list[Event]:
    T = va.shape[1]
    out: list[Event] = []
    for B in (0, 1):
        A = 1 - B
        for s, e in segments(va[B]):
            if s == 0 or not (va[A, s] or va[A, s - 1]):
                continue                      # B did not start while A was talking
            if va[A, max(0, s - cfg.prior_win):s].sum() < cfg.prior_active:
                continue
            b_len = e - s
            # end of A's current run (the one overlapping B's onset)
            a_start = s if va[A, s] else s - 1
            a_end = _run_end(va[A], a_start)
            if b_len <= cfg.max_bc:
                # A must still be talking after B stops (allow a short dip)
                if va[A, e:min(T, e + cfg.bc_resume)].any() or a_end > e:
                    out.append(Event(conv_id, "overlap", "backchannel", s, A, B, b_len=b_len))
                continue
            if b_len >= cfg.min_shift and a_end <= s + cfg.yield_win and a_end < e:
                # and A does not come straight back while B holds the floor
                if not va[A, a_end:min(e, a_end + cfg.min_pause)].any():
                    out.append(Event(conv_id, "overlap", "interruption", s, A, B, b_len=b_len))
    return out


def transcript_agreement(events: list[Event], handoff_frames: np.ndarray,
                         taker: np.ndarray, cfg: EventConfig) -> None:
    """Fill ev.tx_agree using transcript floor changes (in-place).

    A transcript handoff to B near the moment B starts => B took the floor.
    shift / interruption should have one; hold / hold_bc / backchannel should not.
    """
    ho = np.asarray(handoff_frames, np.int64)
    tk = np.asarray(taker, np.int64)
    for ev in events:
        if ev.task == "pause":
            lo, hi = ev.frame, ev.frame + max(ev.gap, 0) + cfg.tx_tol
        else:
            lo, hi = ev.frame - cfg.tx_tol, ev.frame + cfg.yield_win + cfg.tx_tol
        took = bool(((ho >= lo - cfg.tx_tol) & (ho <= hi) & (tk == ev.other)).any())
        floor_change = ev.label in ("shift", "interruption")
        ev.tx_agree = int(took == floor_change)


def extract_events(va: np.ndarray, cfg: EventConfig | None = None, conv_id: str = "",
                   handoff_frames=None, taker=None) -> list[Event]:
    cfg = cfg or EventConfig()
    evs = pause_events(va, cfg, conv_id) + overlap_events(va, cfg, conv_id)
    evs.sort(key=lambda e: (e.frame, e.task))
    if handoff_frames is not None and taker is not None:
        transcript_agreement(evs, handoff_frames, taker, cfg)
    return evs


def summarize(events: list[Event]) -> dict:
    from collections import Counter
    c = Counter((e.task, e.label) for e in events)
    agree = [e.tx_agree for e in events if e.tx_agree >= 0]
    return {"counts": {f"{t}/{l}": n for (t, l), n in sorted(c.items())},
            "tx_agree_rate": (float(np.mean(agree)) if agree else None)}
