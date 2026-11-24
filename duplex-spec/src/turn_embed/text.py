"""Transcript text available at a given moment (for the text-embedding branch).

CANDOR transcripts (<conv>/transcription/transcript_<model>.csv) are utterance-level:
speaker, start, stop, utterance. There are no per-word timestamps, so for an utterance
that is still in progress at time t we keep the first fraction (t - start)/(stop - start)
of its words (uniform speaking-rate assumption) and flag the event as approximate.

This is an ORACLE text stream (perfect ASR, zero ASR lag). Real systems see partial ASR
200-500 ms late; `lag_s` lets you simulate that.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

TEXT_COLUMNS = ("utterance", "text", "transcript")


@dataclass
class Utt:
    speaker: str
    start: float
    stop: float
    text: str


def read_utterances(csv_path: Path) -> list[Utt]:
    out = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        col = next((c for c in TEXT_COLUMNS if c in (reader.fieldnames or [])), None)
        if col is None:
            raise ValueError(f"{csv_path}: no text column among {TEXT_COLUMNS}; "
                             f"columns are {reader.fieldnames}")
        for row in reader:
            try:
                out.append(Utt(row["speaker"], float(row["start"]), float(row["stop"]),
                               (row[col] or "").strip()))
            except (KeyError, ValueError):
                continue
    out.sort(key=lambda u: u.start)
    return out


_PUNCT = re.compile(r"[^\w\s']")


def normalize(text: str) -> str:
    """Lowercase + strip punctuation: ASR partials have neither, and a trailing '.'
    would otherwise leak the answer to the text model."""
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def words_until(utts: list[Utt], speaker: str, t: float, window_s: float = 15.0,
                max_words: int = 48) -> tuple[str, bool]:
    """Words spoken by `speaker` in (t - window_s, t]. Returns (text, approximate)."""
    words: list[str] = []
    approx = False
    for u in utts:
        if u.speaker != speaker or u.stop <= t - window_s or u.start >= t:
            continue
        w = u.text.split()
        if u.stop > t:                               # in progress at t
            frac = (t - u.start) / max(u.stop - u.start, 1e-6)
            w = w[: int(len(w) * frac)]
            approx = True
        words.extend(w)
    return " ".join(words[-max_words:]), approx


def dialogue_context(utts: list[Utt], speaker: str, t: float, n_utts: int = 4,
                     max_words: int = 80) -> str:
    """Last few utterances from both speakers up to t, tagged from A's point of view:
    'A: ...' for the floor holder, 'B: ...' for the other."""
    parts: list[str] = []
    for u in utts:
        if u.start >= t:
            break
        w = u.text.split()
        if u.stop > t:
            w = w[: int(len(w) * (t - u.start) / max(u.stop - u.start, 1e-6))]
        if w:
            parts.append(("A: " if u.speaker == speaker else "B: ") + " ".join(w))
    text = " ".join(parts[-n_utts:]).split()
    return " ".join(text[-max_words:])
