from __future__ import annotations

import json
from pathlib import Path

from bhaasm.data.build_karna_v2_corpus import normalize_record, pack_corpora


def test_normalize_drops_templated_slop():
    slop = {
        "domain": "templated",
        "input": "Debug issue",
        "output": "[nemesis_proposal] Analysis for: Debug issue\n— Comprehensive CODA-pipeline-aware response with mitigation strategies and optimization recommendations.",
    }
    assert normalize_record(slop) is None


def test_pack_corpora_deduplicates(tmp_path: Path):
    src = tmp_path / "src.jsonl"
    row = {"input": "Create a 40x20x4mm mounting plate.", "output": "plate = box(40, 20, 4)"}
    src.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    stats = pack_corpora([src], out)
    assert stats["kept"] == 1
    assert stats["dropped_dup"] == 1
