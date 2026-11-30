# Copyright (c) 2022-2026 Jakub Więckowski & contributors

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .base import IFMCDAMethod
from pyifdm.utils.score import chen_score_1


class ifWASPAS(IFMCDAMethod):
    """Intuitionistic Fuzzy WASPAS (Weighted Aggregated Sum Product Assessment)."""

    descending = True
    requires_mixed_types = False

    def __init__(
        self,
        score: Callable = chen_score_1,
        normalization: Optional[Callable] = None,
        v: float = 0.5,
        logger=None,
    ) -> None:
        super().__init__(logger=logger)
        self.score = score
        self.normalization = normalization
        self.v = float(v)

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

        wsm_p = 1 - np.prod((1 - nmatrix[:, :, 0]) ** w[:, 0], axis=1)
        wsm_q = np.prod((nmatrix[:, :, 1] ** w[:, 1]), axis=1)
        Q1 = 0.5 * (self.score(np.vstack([wsm_p, wsm_q]).T) + 1)
        self._log_step("wsm_score", Q1, "WSM-based assessment score")

        wpm_p = np.prod(nmatrix[:, :, 0] ** w[:, 0], axis=1)
        wpm_q = 1 - np.prod((1 - nmatrix[:, :, 1]) ** w[:, 1], axis=1)
        Q2 = 0.5 * (self.score(np.vstack([wpm_p, wpm_q]).T) + 1)
        self._log_step("wpm_score", Q2, "WPM-based assessment score")

        prefs = np.asarray(self.v * Q1 + (1 - self.v) * Q2, dtype=float)
        self._log_step("preferences", prefs, "Combined WASPAS assessment score")
        
        return prefs