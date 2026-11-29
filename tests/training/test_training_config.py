"""Tests for portable Tune configuration overrides."""

import pytest

from tributo.exceptions import JobConfigurationError
from tributo.training.config import apply_dot_overrides


class TestApplyDotOverrides:
    def test_simple_path(self) -> None:
        result = apply_dot_overrides({"a": 1}, {"a": 99})
        assert result == {"a": 99}

    def test_nested_path(self) -> None:
        result = apply_dot_overrides(
            {"training": {"lr": 0.01}},
            {"training.lr": 0.05},
        )
        assert result == {"training": {"lr": 0.05}}

    def test_deeply_nested_path(self) -> None:
        result = apply_dot_overrides(
            {"model": {"gradient_boosted_trees": {"max_depth": 3}}},
            {"model.gradient_boosted_trees.max_depth": 7},
        )
        assert result == {"model": {"gradient_boosted_trees": {"max_depth": 7}}}

    def test_creates_intermediate_dicts(self) -> None:
        result = apply_dot_overrides(
            {},
            {"a.b.c": 42},
        )
        assert result == {"a": {"b": {"c": 42}}}

    def test_input_not_mutated(self) -> None:
        config = {"x": 1}
        apply_dot_overrides(config, {"y": 2})
        assert config == {"x": 1}

    def test_multiple_overrides(self) -> None:
        result = apply_dot_overrides(
            {"a": {"x": 1, "y": 2}},
            {"a.x": 10, "a.y": 20},
        )
        assert result == {"a": {"x": 10, "y": 20}}

    def test_empty_dot_path_raises(self) -> None:
        with pytest.raises(JobConfigurationError, match="Invalid dot-path"):
            apply_dot_overrides({}, {"": 1})

    def test_double_dot_raises(self) -> None:
        with pytest.raises(JobConfigurationError, match="empty segment"):
            apply_dot_overrides({}, {"a..b": 1})

    def test_leading_dot_raises(self) -> None:
        with pytest.raises(JobConfigurationError, match="empty segment"):
            apply_dot_overrides({}, {".a": 1})

    def test_trailing_dot_raises(self) -> None:
        with pytest.raises(JobConfigurationError, match="empty segment"):
            apply_dot_overrides({}, {"a.": 1})

    def test_scalar_intermediate_raises(self) -> None:
        with pytest.raises(JobConfigurationError, match="Cannot descend"):
            apply_dot_overrides({"x": 42}, {"x.y": 99})
