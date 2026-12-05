"""Tests for the turn_embed pipeline (numpy + scikit-learn only; no GPU, no data)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from turn_embed.activity import energy_va, segments, smooth_va, token_va
from turn_embed.events import EventConfig, extract_events, overlap_events, pause_events
from turn_embed.text import Utt, dialogue_context, normalize, words_until

ROOT = Path(__file__).resolve().parents[1]


def va_from(spans, T):
    """spans: {ch: [(start, end), ...]} -> bool [2, T]."""
    va = np.zeros((2, T), bool)
    for ch, ss in spans.items():
        for s, e in ss:
            va[ch, s:e] = True
    return va


# ------------------------------------------------------------------ activity
def test_smooth_fills_gap_and_drops_click():
    va = va_from({0: [(0, 10), (11, 20), (30, 31)]}, 40)
    out = smooth_va(va)
    assert out[0, :20].all()            # 1-frame gap bridged
    assert not out[0, 30]               # 1-frame click removed


def test_energy_va_detects_tone_bursts():
    sr = 16000
    t = np.arange(sr * 4) / sr
    x = np.zeros((2, len(t)), np.float32)
    x[0, : sr] = 0.3 * np.sin(2 * np.pi * 200 * t[: sr])          # L speaks 0-1 s
    x[1, 2 * sr: 3 * sr] = 0.3 * np.sin(2 * np.pi * 150 * t[: sr])  # R speaks 2-3 s
    x += 1e-4 * np.random.default_rng(0).standard_normal(x.shape).astype(np.float32)
    va = energy_va(x, sr)
    assert va.shape == (2, 50)
    assert va[0, 1:11].all() and not va[0, 15:].any()
    assert va[1, 26:36].all() and not va[1, :24].any()


def test_token_va():
    tok = np.zeros((2, 8, 20), np.int64)
    tok[0, 0, 5:10] = 7
    va = token_va(tok)
    assert va[0, 5:10].all() and not va[0, :5].any() and not va[1].any()


def test_segments():
    assert segments(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]


# ------------------------------------------------------------------ events
def test_hold():
    va = va_from({0: [(0, 30), (35, 60)]}, 80)
    ev = pause_events(va, EventConfig())
    assert [(e.label, e.frame, e.gap, e.speaker) for e in ev] == [("hold", 30, 5, 0)]


def test_shift():
    va = va_from({0: [(0, 30)], 1: [(35, 60)]}, 80)
    ev = pause_events(va, EventConfig())
    assert [(e.label, e.frame, e.speaker, e.other) for e in ev] == [("shift", 30, 0, 1)]


def test_short_pause_ignored():
    va = va_from({0: [(0, 30), (32, 60)]}, 80)      # 2-frame gap < min_pause
    assert pause_events(va, EventConfig()) == []


def test_backchannel_inside_pause():
    va = va_from({0: [(0, 30), (40, 70)], 1: [(33, 36)]}, 90)
    ev = pause_events(va, EventConfig())
    assert [e.label for e in ev] == ["hold_bc"]


def test_overlap_backchannel_vs_interruption():
    cfg = EventConfig()
    bc = va_from({0: [(0, 60)], 1: [(30, 34)]}, 80)
    assert [e.label for e in overlap_events(bc, cfg)] == ["backchannel"]
    intr = va_from({0: [(0, 35)], 1: [(30, 60)]}, 80)
    assert [e.label for e in overlap_events(intr, cfg)] == ["interruption"]
    talk_through = va_from({0: [(0, 70)], 1: [(30, 50)]}, 80)   # A never yields
    assert overlap_events(talk_through, cfg) == []


def test_transcript_agreement():
    va = va_from({0: [(0, 30), (65, 90)], 1: [(35, 60)]}, 100)
    ev = extract_events(va, EventConfig(), "c", handoff_frames=np.array([35]),
                        taker=np.array([1]))
    shift = [e for e in ev if e.label == "shift"]
    assert shift and shift[0].tx_agree == 1
    ev2 = extract_events(va, EventConfig(), "c", handoff_frames=np.array([], np.int64),
                         taker=np.array([], np.int64))
    assert [e for e in ev2 if e.label == "shift"][0].tx_agree == 0


# ------------------------------------------------------------------ text
def test_text_prefix_and_context():
    utts = [Utt("a", 0.0, 2.0, "Hello there, how are you?"),
            Utt("b", 2.5, 3.0, "Good."),
            Utt("a", 3.5, 5.5, "I went to the store today")]
    txt, approx = words_until(utts, "a", 4.5)
    assert txt.startswith("Hello there") and txt.endswith("you? I went to") and approx
    assert normalize("Good, thanks!") == "good thanks"
    ctx = dialogue_context(utts, "a", 3.2)
    assert ctx == "A: Hello there, how are you? B: Good."


# ------------------------------------------------------------------ probe
def test_probe_separable():
    pytest.importorskip("sklearn")
    from turn_embed.probe import run_probe, select_layer
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    X = rng.standard_normal((n, 5)) + y[:, None] * 1.5
    g = np.repeat(np.arange(20), n // 20)
    tr, ev = g < 15, g >= 15
    r = run_probe("x", X[tr], y[tr], g[tr], X[ev], y[ev], g[ev], n_boot=50)
    assert r.auc > 0.9 and r.auc_lo <= r.auc <= r.auc_hi
    X3 = np.stack([rng.standard_normal((n, 5)), X], 1)       # layer 1 is informative
    assert select_layer(X3[tr], y[tr], g[tr])[0] == 1


# ------------------------------------------------------------------ end-to-end (va encoder)
def test_pipeline_smoke(tmp_path):
    pytest.importorskip("sklearn")
    from turn_embed.events import EventConfig, extract_events
    rng = np.random.default_rng(1)
    work = tmp_path / "work"
    (work / "va").mkdir(parents=True)
    (work / "events").mkdir()
    for c in range(12):
        T = 3000
        va = np.zeros((2, T), bool)
        t, spk = 0, 0
        while t < T - 100:
            n = int(rng.integers(15, 60))
            va[spk, t:t + n] = True
            t += n + int(rng.integers(3, 12))
            if rng.random() < 0.5:
                spk = 1 - spk
        cid = f"conv{c:02d}"
        np.save(work / "va" / f"{cid}.npy", va)
        evs = extract_events(va, EventConfig(), cid)
        with (work / "events" / f"{cid}.jsonl").open("w") as f:
            for e in evs:
                e.split = "train" if c < 9 else "eval"
                f.write(json.dumps(e.to_dict()) + "\n")
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    subprocess.run([sys.executable, str(ROOT / "scripts/turn/02_extract_features.py"),
                    "--encoder", "va", "--work", str(work), "--offsets", "0,2",
                    "--manifests", ""], check=True, env=env, capture_output=True)
    res = subprocess.run([sys.executable, str(ROOT / "scripts/turn/03_run_probes.py"),
                          "--work", str(work), "--task", "pause", "--n-boot", "50",
                          "--sets", "va_off0", "va_off2"],
                         check=True, env=env, capture_output=True, text=True)
    out = json.loads((work / "results" / "pause.json").read_text())
    assert [r["name"] for r in out] == ["va_off0", "va_off2"], res.stdout


def test_mimi_decode_va_with_fake_decoder():
    torch = pytest.importorskip("torch")
    from turn_embed.activity import mimi_decode_va

    class FakeMimi:
        sample_rate = 24000

        def decode(self, codes):                     # loud where cb0 != 0, quiet elsewhere
            hop = 1920
            loud = (codes[0, 0] != 0).float().repeat_interleave(hop)
            t = torch.arange(len(loud)) / 24000.0
            pcm = 0.3 * loud * torch.sin(2 * torch.pi * 200 * t) + 1e-4 * torch.randn(len(loud))
            return pcm[None, None]

    tok = np.zeros((2, 8, 600), np.int64)
    tok[0, 0, 100:200] = 5          # L speaks frames 100-199
    tok[1, 0, 300:350] = 7          # R speaks frames 300-349
    va = mimi_decode_va(tok, FakeMimi(), device="cpu", chunk=250)
    assert va.shape == (2, 600)
    assert va[0, 101:199].all() and not va[0, 210:].any() and not va[0, :95].any()
    assert va[1, 301:349].all() and not va[1, :295].any()


def test_sequence_model_smoke(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from turn_embed.events import EventConfig, extract_events
    rng = np.random.default_rng(2)
    work = tmp_path / "work"
    cache = tmp_path / "cache"
    for d in (work / "va", work / "events", cache):
        d.mkdir(parents=True)
    for c in range(10):
        T = 1500
        va = np.zeros((2, T), bool)
        t, spk = 0, 0
        while t < T - 100:
            n = int(rng.integers(15, 60))
            va[spk, t:t + n] = True
            t += n + int(rng.integers(3, 12))
            if rng.random() < 0.5:
                spk = 1 - spk
        cid = f"conv{c:02d}"
        np.save(work / "va" / f"{cid}.npy", va)
        np.save(cache / f"{cid}.npy", rng.standard_normal((2, 16, T)).astype(np.float16))
        with (work / "events" / f"{cid}.jsonl").open("w") as f:
            for e in extract_events(va, EventConfig(), cid):
                e.split = "train" if c < 7 else "eval"
                f.write(json.dumps(e.to_dict()) + "\n")
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    res = subprocess.run([sys.executable, str(ROOT / "scripts/turn/04_sequence_model.py"),
                          "--work", str(work), "--cache-dir", str(cache), "--manifests", "",
                          "--device", "cpu", "--task", "pause", "--wins", "1,6",
                          "--seeds", "0", "--epochs", "2", "--n-boot", "20"],
                         env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    out = json.loads((work / "results" / "seq_pause.json").read_text())
    assert [r["win"] for r in out] == [1, 6] and all(0 <= r["auc"] <= 1 for r in out)


# ------------------------------------------------------------------ VAP
def test_vap_states_and_swap():
    from turn_embed.vap import HORIZON, SWAP, TABLE, encode_states, event_scores
    T = 100
    va = np.zeros((2, T), bool)
    va[0, :40] = True                  # A talks until frame 40
    va[1, 45:] = True                  # B from frame 45
    lab = encode_states(va)
    assert (lab[T - HORIZON:] == -1).all() and (lab[: T - HORIZON] >= 0).all()
    # at t=10: A active in all 4 bins (frames 11..35), B silent
    assert TABLE[lab[10], 0].all() and not TABLE[lab[10], 1].any()
    # at t=39: A silent in all bins, B active in the later bins
    assert not TABLE[lab[39], 0].any() and TABLE[lab[39], 1, 2:].all()
    assert (SWAP[SWAP] == np.arange(256)).all()
    assert (TABLE[SWAP][:, 0] == TABLE[:, 1]).all()
    # a distribution putting all mass on "B takes over" scores 1 when A=ch0, 0 when A=ch1
    p = np.zeros((2, 256)); p[:, lab[39]] = 1
    s = event_scores(p, np.array([0, 1]))
    assert s["future"][0] == 1.0 and s["future"][1] == 0.0


def test_vap_smoke(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from turn_embed.events import EventConfig, extract_events
    rng = np.random.default_rng(3)
    work, cache = tmp_path / "work", tmp_path / "cache"
    for d in (work / "va", work / "events", cache):
        d.mkdir(parents=True)
    for c in range(10):
        T = 1200
        va = np.zeros((2, T), bool)
        t, spk = 0, 0
        while t < T - 100:
            n = int(rng.integers(15, 60))
            va[spk, t:t + n] = True
            t += n + int(rng.integers(3, 12))
            if rng.random() < 0.5:
                spk = 1 - spk
        cid = f"conv{c:02d}"
        np.save(work / "va" / f"{cid}.npy", va)
        np.save(cache / f"{cid}.npy", rng.standard_normal((2, 8, T)).astype(np.float16))
        with (work / "events" / f"{cid}.jsonl").open("w") as f:
            for e in extract_events(va, EventConfig(), cid):
                e.split = "train" if c < 7 else "eval"
                f.write(json.dumps(e.to_dict()) + "\n")
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    res = subprocess.run([sys.executable, str(ROOT / "scripts/turn/05_vap.py"),
                          "--work", str(work), "--cache-dir", str(cache), "--manifests", "",
                          "--device", "cpu", "--epochs", "2", "--batch", "4", "--chunk", "100",
                          "--hidden", "16", "--offsets", "0", "--n-boot", "20"],
                         env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    out = json.loads((work / "results" / "vap.json").read_text())
    assert {r["task"] for r in out} <= {"pause", "overlap"} and len(out) in (3, 6)
    assert {r["readout"] for r in out} == {"zero-shot now", "zero-shot future", "probe on 256-state dist."}
    assert (work / "vap" / "vap_seed0.pt").exists()
