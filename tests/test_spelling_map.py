from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

from build_manifest import apply_spelling_map, load_spelling_map


def _write_map(path: Path, rows: list[tuple[str, str, str]]) -> Path:
    frame = pd.DataFrame(rows, columns=["kata_k3", "usulan", "keputusan"])
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def test_load_spelling_map_reads_every_decision(tmp_path):
    path = _write_map(tmp_path / "map.csv", [
        ("koyo", "kaya", "ya"),
        ("onok", "anak", "ganti:ana"),
        ("loro", "lara", "tidak"),
        ("halo", "hala", ""),
        ("indonesia", "", "ganti:Indonesia"),  # only differs in case -> no-op
    ])
    assert load_spelling_map(path) == {"koyo": "kaya", "onok": "ana"}


def test_load_spelling_map_rejects_unknown_decision_and_chains(tmp_path):
    with pytest.raises(ValueError, match="tidak dikenal"):
        load_spelling_map(_write_map(tmp_path / "typo.csv", [("ayo", "aya", "tiak")]))
    with pytest.raises(ValueError, match="dipetakan lagi"):
        load_spelling_map(_write_map(tmp_path / "chain.csv", [
            ("kyo", "kya", "ganti:koyo"),
            ("koyo", "kaya", "ya"),
        ]))


def test_apply_spelling_map_replaces_whole_words_only():
    mapping = {"opo": "apa", "yo": "ya"}
    assert apply_spelling_map("yo opo kabare", mapping) == "ya apa kabare"
    assert apply_spelling_map("ngopo yoan", mapping) == "ngopo yoan"
