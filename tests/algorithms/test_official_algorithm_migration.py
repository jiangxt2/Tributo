"""Registration and metadata boundaries for built-in algorithms."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from tributo.exceptions import JobConfigurationError
from tributo.plugin import _iter_entry_points


class _Distribution:
    def __init__(self, name: str) -> None:
        self.name = name


class _EntryPoint:
    def __init__(self, name: str, distribution: str) -> None:
        self.name = name
        self.value = "unused:descriptor"
        self.dist = _Distribution(distribution)


@pytest.mark.parametrize(
    ("group", "name"),
    [
        ("tributo.algorithms", "xgboost.framework_native"),
        ("tributo.exporters", "official-xgboost-ubj-v1"),
        ("tributo.validators", "official-xgboost-native-runtime-v1"),
        ("tributo.model_flavors", "official-xgboost-native-v1"),
    ],
)
def test_duplicate_official_plugin_is_rejected_before_loading(
    group: str, name: str
) -> None:
    entries = [_EntryPoint(name, "tributo"), _EntryPoint(name, "tributo-algorithms")]
    with patch("tributo.plugin.entry_points", return_value=entries):
        with pytest.raises(JobConfigurationError, match="uninstall tributo-algorithms"):
            list(_iter_entry_points(group))


def test_unrelated_third_party_duplicate_is_not_a_migration_collision() -> None:
    entries = [_EntryPoint("custom", "tributo"), _EntryPoint("custom", "third-party")]
    with patch("tributo.plugin.entry_points", return_value=entries):
        assert len(list(_iter_entry_points("tributo.algorithms"))) == 2


def test_documented_xgboost_filter_retains_all_required_plugins() -> None:
    import os
    from pathlib import Path

    from tributo.plugin import _entry_point_enabled, _get_enabled_plugins

    docs = Path(__file__).resolve().parents[2] / "docs/algorithms/getting-started.md"
    line = next(
        line
        for line in docs.read_text().splitlines()
        if line.startswith("export TRIBUTO_PLUGINS=")
    )
    value = line.split('"', 2)[1]
    selected = (
        ("tributo.algorithms", "xgboost.framework_native"),
        ("tributo.exporters", "official-xgboost-onnx-v1"),
        ("tributo.exporters", "official-xgboost-ubj-v1"),
        ("tributo.validators", "official-xgboost-native-runtime-v1"),
        ("tributo.model_flavors", "official-xgboost-native-v1"),
    )
    with patch.dict(os.environ, {"TRIBUTO_PLUGINS": value}):
        selectors = _get_enabled_plugins()
        assert all(
            _entry_point_enabled(_EntryPoint(name, "tributo"), group, selectors)
            for group, name in selected
        )
        assert not _entry_point_enabled(
            _EntryPoint("external", "third-party"), "tributo.algorithms", selectors
        )
