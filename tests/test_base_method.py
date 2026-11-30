# Copyright (c) 2026 contributors – unit tests for IFMCDAMethod base class

"""Structural unit tests for the unified method API including logging."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pyifdm.methods.base import IFMCDAMethod
from pyifdm.step_logger import StepLogger


class _StubMethod(IFMCDAMethod):
    """Minimal concrete method for testing the base class."""

    descending = True
    requires_mixed_types = False

    def _evaluate(self, matrix, weights, types):
        self._log_step("input_matrix", matrix, "Decision matrix passed to the method")
        prefs = matrix[:, :, 0].sum(axis=1)
        self._log_step("preferences", prefs, "Sum of membership degrees")
        return prefs


class _StubMixedMethod(IFMCDAMethod):
    descending = True
    requires_mixed_types = True

    def _evaluate(self, matrix, weights, types):
        return matrix[:, :, 0].sum(axis=1)


def _sample_data(mixed=True):
    matrix = np.array(
        [
            [[0.5, 0.3], [0.6, 0.2], [0.4, 0.4]],
            [[0.7, 0.1], [0.3, 0.5], [0.55, 0.25]],
            [[0.4, 0.4], [0.5, 0.3], [0.6, 0.2]],
        ]
    )
    weights = np.array([0.3, 0.3, 0.4])
    types = np.array([1, -1, 1]) if mixed else np.array([1, 1, 1])
    return matrix, weights, types


# ------------------------------------------------------------------
# Core API
# ------------------------------------------------------------------

def test_call_stores_preferences():
    method = _StubMethod()
    assert method.preferences is None
    matrix, weights, types = _sample_data()
    prefs = method(matrix, weights, types)
    assert method.preferences is not None
    assert np.allclose(prefs, method.preferences)
    assert prefs.shape == (3,)


def test_rank_before_call_raises():
    method = _StubMethod()
    with pytest.raises(
        AttributeError, match="before requesting a ranking|before assessment"
    ):
        method.rank()


def test_rank_after_call():
    method = _StubMethod()
    matrix, weights, types = _sample_data()
    prefs = method(matrix, weights, types)
    ranking = method.rank()
    assert ranking.shape == prefs.shape
    assert ranking[np.argmax(prefs)] == pytest.approx(1.0)


def test_mixed_types_enforced():
    method = _StubMixedMethod()
    matrix, weights, types = _sample_data(mixed=False)
    with pytest.raises(ValueError, match="identical"):
        method(matrix, weights, types)


def test_invalid_matrix_rejected():
    method = _StubMethod()
    matrix, weights, types = _sample_data()
    matrix = matrix.copy()
    matrix[0, 0] = [0.9, 0.3]  # μ+ν > 1
    with pytest.raises(ValueError):
        method(matrix, weights, types)


def test_repr():
    method = _StubMethod()
    assert "StubMethod" in repr(method) or "_StubMethod" in repr(method)


def test_cannot_instantiate_abstract():
    with pytest.raises(TypeError):
        IFMCDAMethod()


def test_method_name():
    method = _StubMethod()
    assert method.method_name == "_StubMethod"


# ------------------------------------------------------------------
# intermediate_results + logging
# ------------------------------------------------------------------

def test_intermediate_results_populated():
    method = _StubMethod()
    matrix, weights, types = _sample_data()
    prefs = method(matrix, weights, types)

    assert "input_matrix" in method.intermediate_results
    assert "preferences" in method.intermediate_results
    entry = method.intermediate_results["input_matrix"]
    assert entry["shape"] == list(matrix.shape)
    assert "description" in entry
    stored_prefs = method.intermediate_results["preferences"]["data"]
    assert np.allclose(stored_prefs, prefs)


def test_intermediate_results_cleared_between_runs():
    method = _StubMethod()
    matrix, weights, types = _sample_data()
    method(matrix, weights, types)
    keys_first = set(method.intermediate_results)
    method(matrix, weights, types)
    assert set(method.intermediate_results) == keys_first


def test_logger_console(capsys):
    logger = StepLogger(output="console")
    method = _StubMethod(logger=logger)
    matrix, weights, types = _sample_data()
    method(matrix, weights, types)

    assert len(logger.steps) == 2
    assert logger.steps[0]["name"] == "input_matrix"
    out = capsys.readouterr().out
    assert "Intermediate Results" in out
    assert "input_matrix" in out


def test_logger_json(tmp_path: Path):
    path = tmp_path / "stub_steps"
    logger = StepLogger(output="json", path=path)
    method = _StubMethod(logger=logger)
    matrix, weights, types = _sample_data()
    method(matrix, weights, types)

    out = path.with_suffix(".json")
    assert out.exists()
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["method"] == "_StubMethod"
    assert len(doc["steps"]) == 2
    assert doc["steps"][0]["name"] == "input_matrix"


def test_invalid_logger_type():
    method = _StubMethod(logger="bad")  # type: ignore[arg-type]
    matrix, weights, types = _sample_data()
    with pytest.raises(TypeError, match="StepLogger"):
        method(matrix, weights, types)


def test_logger_none_skips_file_output(tmp_path: Path):
    method = _StubMethod(logger=None)
    matrix, weights, types = _sample_data()
    method(matrix, weights, types)
    assert method.intermediate_results  # still stored
    assert not list(tmp_path.glob("*"))
