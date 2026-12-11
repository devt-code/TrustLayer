"""The challenger's verdict and report (ml/challenger.py). LightGBM itself isn't imported
here: on macOS it can clash with scikit-learn's OpenMP library in one process, so it only
runs in `make challenger`."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml import challenger


def _logistic(caught: dict[str, float]) -> dict:
    at = [
        {"rate": 0.01, "caught": 0.9, "false_alarms": 0.009},
        {"rate": 0.001, "caught": 0.8, "false_alarms": 0.001},
    ]
    return {
        "model": {"sha256": "ab" * 32},
        "test": {"auc": 0.99, "average_precision": 0.98, "at": at},
        "held_out": [{"family": f, "caught": [c, c - 0.1]} for f, c in caught.items()],
    }


def _challenger(caught: dict[str, float]) -> dict:
    at = [
        {"rate": 0.01, "caught": 0.92, "false_alarms": 0.01},
        {"rate": 0.001, "caught": 0.81, "false_alarms": 0.001},
    ]
    return {
        "params": challenger.PARAMS,
        "test": {
            "rounds": 120,
            "auc": 0.991,
            "average_precision": 0.985,
            "at": at,
            "by_family": [],
        },
        "held_out": [
            {
                "family": f,
                "rounds": 90,
                "attacks": 100,
                "caught": [c, c],
                "false_alarms": [0.01, 0.001],
                "auc": 0.9,
            }
            for f, c in caught.items()
        ],
    }


def test_the_challenger_needs_to_win_by_the_margin() -> None:
    logistic = _logistic({"a": 0.50, "b": 0.70})
    close = challenger.compare(_challenger({"a": 0.51, "b": 0.70}), logistic)
    assert close["difference"] == pytest.approx(0.005) and not close["earns_a_place"]
    clear = challenger.compare(_challenger({"a": 0.56, "b": 0.70}), logistic)
    assert clear["difference"] == pytest.approx(0.03) and clear["earns_a_place"]


def test_both_runs_must_hold_out_the_same_families() -> None:
    with pytest.raises(ValueError, match="different families"):
        challenger.compare(_challenger({"a": 0.5}), _logistic({"a": 0.5, "b": 0.5}))


def test_the_report_says_which_model_stays() -> None:
    logistic = _logistic({"a": 0.50, "b": 0.70})
    found = challenger.report(_challenger({"a": 0.51, "b": 0.70}), logistic)
    page = challenger.render(found, logistic)
    assert "The logistic regression stays" in page and "| a | 50.0% | 51.0% |" in page
    lines = challenger.summary(found, logistic, 61.0, Path("ml/reports")).splitlines()
    assert (
        lines[0] == "Challenger (61 s)"
        and lines[-2] == "  Verdict:   the logistic regression stays"
    )
    won = challenger.report(_challenger({"a": 0.60, "b": 0.75}), logistic)
    assert "LightGBM earns its place" in challenger.render(won, logistic)
