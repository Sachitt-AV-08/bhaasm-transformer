from __future__ import annotations

import shutil

import pytest

from bhaasm.data.orvima_forma_dataset import build_records
from bhaasm.forma.bridge import FormaBridge, ORVIMA_TOOL_GBNF, load_forma_gbnf


def test_forma_gbnf_loads_cleanly():
    grammar = load_forma_gbnf()
    assert "pipe-call" in grammar
    assert '"bevel"' in grammar
    assert "browse_" not in grammar
    assert 'tool' in ORVIMA_TOOL_GBNF
    assert 'args' in ORVIMA_TOOL_GBNF


def test_forma_strict_eval_if_installed():
    if not (shutil.which("forma-3d") or shutil.which("forma")):
        pytest.skip("forma-3d CLI not installed")
    bridge = FormaBridge(unit="mm")
    res = bridge.eval_strict("part = box(20, 10, 4) | cut(cyl(2, 6))")
    assert res.ok is True
    assert res.watertight is True
    assert res.non_manifold == 0


def test_orvima_forma_dataset_verified_builds():
    verify = bool(shutil.which("forma-3d") or shutil.which("forma"))
    records = build_records(verify_forma=verify)
    assert len(records) >= 8
    tasks = {r["task"] for r in records}
    assert {"orvima_tool_call", "forma_3d_pipe", "direct_technical_qa"}.issubset(tasks)
