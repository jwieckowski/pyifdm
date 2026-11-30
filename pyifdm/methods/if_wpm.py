# Copyright (c) 2022-2026 Jakub Więckowski & contributors

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .base import IFMCDAMethod
from pyifdm.utils.score import chen_score_1


class ifWPM(IFMCDAMethod):
    """Intuitionistic Fuzzy WPM (Weighted Product Model)."""

    descending = True
    requires_mixed_types = False

    def __init__(
        self,
        score: Callable = chen_score_1,
        normalization: Optional[Callable] = None,
        logger=None,
    ) -> None:
        super().__init__(logger=logger)
        self.score = score
        self.normalization = normalization

    def _evaluate(
        self,
        matrix: np.ndarray,
        weights: np.ndarray,
        types: np.ndarray,
    ) -> np.ndarray:
        if self.normalization is not None:
            nmatrix = np.asarray(self.normalization(matrix, types), dtype=float)
        else:
            nmatrix = np.asarray(matrix, dtype=float).copy()
        self._log_step("normalized_matrix", nmatrix, "Normalized decision matrix")

        w = np.asarray(weights, dtype=float)
        if w.ndim == 1:
            w = np.repeat(w, 2).reshape((len(w), 2))
        self._log_step("weights", w, "Criterion weights (IFS form)")

        wmatrix = np.zeros_like(nmatrix, dtype=float)
        wmatrix[:, :, 0] = nmatrix[:, :, 0] ** w[:, 0]
        wmatrix[:, :, 1] = 1 - (1 - nmatrix[:, :, 1]) ** w[:, 1]
        self._log_step("weighted_matrix", wmatrix, "Weighted decision matrix")

        Q = np.prod(wmatrix, axis=1)
        self._log_step("product_vector", Q, "Product of weighted IFS values")

        prefs = np.array([self.score(q) for q in Q], dtype=float)
        self._log_step("preferences", prefs, "Assessment scores")
        
        return prefs