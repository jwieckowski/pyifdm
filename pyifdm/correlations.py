# Copyright (c) 2022-2026 Jakub Więckowski & contributors

"""Correlation and rank-similarity coefficients for preference / ranking vectors."""

from __future__ import annotations

from typing import Union

import numpy as np

__all__ = [
    "pearson_coef",
    "spearman_coef",
    "weighted_spearman_coef",
    "ws_rank_similarity_coef",
]

ArrayLike = Union[np.ndarray, list]


def _as_1d(x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"Vectors must have the same shape, got {x_arr.shape} and {y_arr.shape}")
    if x_arr.size < 2:
        raise ValueError("Vectors must contain at least two elements")
    return x_arr, y_arr


def pearson_coef(x: ArrayLike, y: ArrayLike) -> float:
    """
    Pearson correlation between two vectors.

    Parameters
    ----------
    x, y :
        Numeric vectors of equal length.

    Returns
    -------
    float
        Correlation coefficient in [-1, 1].
    """
    x_arr, y_arr = _as_1d(x, y)
    sx, sy = np.std(x_arr), np.std(y_arr)
    if sx == 0 or sy == 0:
        return float("nan")
    return float(np.cov(x_arr, y_arr, bias=True)[0, 1] / (sx * sy))


def spearman_coef(x: ArrayLike, y: ArrayLike) -> float:
    """
    Spearman rank correlation between two vectors.

    Note
    ----
    This implementation follows the original pyifdm formula (Pearson on the
    provided values). Pass already ranked data for classical Spearman.
    """
    x_arr, y_arr = _as_1d(x, y)
    sx, sy = np.std(x_arr), np.std(y_arr)
    if sx == 0 or sy == 0:
        return float("nan")
    return float(np.cov(x_arr, y_arr, bias=True)[0, 1] / (sx * sy))


def weighted_spearman_coef(x: ArrayLike, y: ArrayLike) -> float:
    """
    Weighted Spearman correlation between two rankings.

    Parameters
    ----------
    x, y :
        Ranking vectors (position 1 = best, etc.).
    """
    x_arr, y_arr = _as_1d(x, y)
    n = x_arr.shape[0]
    return float(
        1
        - (
            (6 * np.sum((x_arr - y_arr) ** 2 * ((n - x_arr + 1) + (n - y_arr + 1))))
            / (n**4 + n**3 - n**2 - n)
        )
    )


def ws_rank_similarity_coef(x: ArrayLike, y: ArrayLike) -> float:
    """
    WS rank similarity coefficient between two rankings.

    Parameters
    ----------
    x, y :
        Ranking vectors of equal length.
    """
    x_arr, y_arr = _as_1d(x, y)
    n = x_arr.shape[0]
    return float(
        1
        - np.sum(
            2.0 ** (-1.0 * x_arr)
            * (np.abs(x_arr - y_arr))
            / (np.maximum(np.abs(1 - x_arr), np.abs(n - x_arr)))
        )
    )
