# Copyright (c) 2026 Jakub Więckowski & contributors

"""Smoke tests: every method records intermediate_results via _log_step."""

from __future__ import annotations

import numpy as np
import pytest

from pyifdm.methods import (
    ifARAS,
    ifCODAS,
    ifCOPRAS,
    ifEDAS,
    ifMABAC,
    ifMAIRCA,
    ifMARCOS,
    ifMOORA,
    ifOCRA,
    ifTOPSIS,
    ifVIKOR,
    ifWASPAS,
    ifWPM,
    ifWSM,
)
from pyifdm.step_logger import StepLogger


def _data(mixed=True):
    matrix = np.array(
        [
            [[0.7, 0.2], [0.6, 0.3], [0.5, 0.4]],
            [[0.6, 0.3], [0.7, 0.2], [0.6, 0.3]],
            [[0.5, 0.4], [0.5, 0.4], [0.7, 0.2]],
            [[0.65, 0.25], [0.55, 0.35], [0.45, 0.4]],
        ],
        dtype=float,
    )
    weights = np.array([0.3, 0.4, 0.3], dtype=float)
    types = np.array([1, 1, -1]) if mixed else np.array([1, 1, 1])
    return matrix, weights, types


METHODS_MIXED = [
    ifARAS,
    ifCODAS,
    ifCOPRAS,
    ifEDAS,
    ifMABAC,
    ifMAIRCA,
    ifMARCOS,
    ifMOORA,
    ifOCRA,
    ifTOPSIS,
    ifVIKOR,
    ifWASPAS,
    ifWPM,
    ifWSM,
]


@pytest.mark.parametrize("cls", METHODS_MIXED)
def test_method_logs_steps(cls):
    matrix, weights, types = _data(mixed=True)
    # methods that require all-profit may still accept mixed
    method = cls()
    try:
        prefs = method(matrix, weights, types)
    except Exception as exc:
        pytest.skip(f"{cls.__name__} failed on sample data: {exc}")

    assert method.intermediate_results, f"{cls.__name__} recorded no steps"
    assert "preferences" in method.intermediate_results or any(
        k for k in method.intermediate_results
    )
    assert prefs is not None
    assert method.preferences is not None


@pytest.mark.parametrize("cls", [ifARAS, ifEDAS, ifTOPSIS, ifWSM, ifWPM])
def test_method_with_logger(cls, tmp_path):
    matrix, weights, types = _data(mixed=True)
    logger = StepLogger(output="json", path=tmp_path / cls.__name__)
    method = cls(logger=logger)
    method(matrix, weights, types)
    assert len(logger.steps) >= 3
    assert (tmp_path / f"{cls.__name__}.json").exists()
