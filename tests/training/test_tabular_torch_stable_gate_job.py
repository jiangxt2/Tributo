"""Tests for the built-in tabular Torch stability Gate helpers."""

from __future__ import annotations

import json

import pytest

from tests.training.jobs.tabular_torch_stable_gate_job import _decode_cli_result


@pytest.mark.parametrize("indent", [None, 2])
def test_decode_cli_result_accepts_compact_and_pretty_json(indent: int | None) -> None:
    expected = {"status": "succeeded", "execution_receipt": {"workers": []}}
    output = json.dumps(expected, indent=indent)

    assert _decode_cli_result(output) == expected
    assert _decode_cli_result(f"setup log\n{output}\nshutdown log\n") == expected


def test_decode_cli_result_rejects_missing_result() -> None:
    with pytest.raises(ValueError, match="no result JSON"):
        _decode_cli_result('{"status": "succeeded"}')
