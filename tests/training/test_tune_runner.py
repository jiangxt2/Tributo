"""Tests for shared Tune metric and result helpers."""

from array import array
from fractions import Fraction
from unittest.mock import MagicMock

import pytest

from tributo.exceptions import JobExecutionError
from tributo.training._tune_common import _extract_target_metric
from tributo.training.portable_tune import extract_best_params


class BrokenFloat(float):
    """Real scalar whose conversion fails."""

    def __float__(self) -> float:
        raise ValueError("conversion failed")


class TestTargetMetricExtraction:
    """Tests for the strict target metric boundary."""

    @pytest.mark.parametrize(
        ("summary", "expected"),
        [
            ({"loss": 1}, 1.0),
            ({"metrics": {"loss": 0.5}}, 0.5),
            ({"loss": 2, "metrics": {"loss": 2.0}}, 2.0),
            ({"metrics": {"loss": Fraction(1, 4)}}, 0.25),
            ({"metrics": {"loss": Fraction(3, 4)}}, 0.75),
        ],
    )
    def test_accepts_supported_finite_real_scalars(
        self,
        summary: object,
        expected: float,
    ) -> None:
        assert _extract_target_metric(summary, "loss") == expected

    def test_accepts_reserved_metric_name_from_nested_metrics(self) -> None:
        assert _extract_target_metric({"metrics": {"metrics": 0.3}}, "metrics") == 0.3

    def test_accepts_reserved_metric_name_from_direct_metrics(self) -> None:
        assert _extract_target_metric({"metrics": 0.3}, "metrics") == 0.3

    @pytest.mark.parametrize(
        ("summary", "message"),
        [
            ({"accuracy": 0.9}, "missing"),
            ({"loss": True}, "bool"),
            ({"loss": "0.5"}, "str"),
            ({"loss": [0.5]}, "list"),
            ({"loss": array("d", [0.5])}, "array"),
            ({"loss": float("nan")}, "finite"),
            ({"loss": float("inf")}, "finite"),
            ({"loss": float("-inf")}, "finite"),
            ({"loss": BrokenFloat(0.5)}, "could not be converted"),
            (None, "NoneType"),
        ],
    )
    def test_rejects_invalid_target_metric(
        self,
        summary: object,
        message: str,
    ) -> None:
        with pytest.raises(JobExecutionError, match=message) as caught:
            _extract_target_metric(summary, "loss")
        assert "loss" in str(caught.value)

    def test_rejects_conflicting_metric_locations(self) -> None:
        with pytest.raises(JobExecutionError, match="ambiguous"):
            _extract_target_metric(
                {"loss": 0.5, "metrics": {"loss": 0.6}},
                "loss",
            )

    def test_error_does_not_render_summary_values(self) -> None:
        secret = "should-not-appear-in-error"
        with pytest.raises(JobExecutionError) as caught:
            _extract_target_metric(
                {"metrics": {"accuracy": 0.9}, "credential": secret},
                "loss",
            )
        assert secret not in str(caught.value)


class TestExtractBestParams:
    """Tests for extract_best_params function."""

    def test_extract_best_params(self):
        """Test extracting best parameters from ResultGrid."""
        # Mock ResultGrid
        mock_result = MagicMock()
        mock_result.config = {"learning_rate": 0.01, "max_depth": 5}

        mock_result_grid = MagicMock()
        mock_result_grid.get_best_result.return_value = mock_result

        result = extract_best_params(mock_result_grid, metric="loss", mode="min")
        assert result == {"learning_rate": 0.01, "max_depth": 5}
        mock_result_grid.get_best_result.assert_called_once_with(
            metric="loss", mode="min"
        )

    def test_extract_best_params_missing_config(self):
        """Test error when best result has no config."""
        mock_result = MagicMock()
        mock_result.config = None

        mock_result_grid = MagicMock()
        mock_result_grid.get_best_result.return_value = mock_result

        with pytest.raises(JobExecutionError, match="No valid config found"):
            extract_best_params(mock_result_grid, metric="loss", mode="min")
