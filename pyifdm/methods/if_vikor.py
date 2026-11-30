# Copyright (c) 2022-2026 Jakub Więckowski & contributors

from __future__ import annotations

from typing import Callable, Optional
import numpy as np

from .base import IFMCDAMethod
from pyifdm.utils.distance import hamming_distance

class ifVIKOR(IFMCDAMethod):
    """Intuitionistic Fuzzy VIKOR. Returns preference rows (S, R, Q); lower is better."""

    descending = False
    requires_mixed_types = False

    def __init__(
        self,
        distance: Callable = hamming_distance,
        normalization: Optional[Callable] = None,
        v: float = 0.5,
        logger=None,
    ) -> None:
        super().__init__(logger=logger)
        self.distance = distance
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
        self._log_step("weights", w, "Criterion weights")

        k = nmatrix.shape[2]
        pis = np.zeros((nmatrix.shape[1], k), dtype=float)
        nis = np.zeros((nmatrix.shape[1], k), dtype=float)
        for j in range(matrix.shape[1]):
            pis[j] = nmatrix[np.argmax(nmatrix[:, j, 0]), j]
            nis[j] = nmatrix[np.argmin(nmatrix[:, j, 0]), j]
        self._log_step("positive_ideal", pis, "Positive ideal solution")
        self._log_step("negative_ideal", nis, "Negative ideal solution")

        f = 1.0
        if "normalized" in self.distance.__name__:
            f = 1 / (2 * matrix.shape[1])

        if any(np.allclose(p, n) for p, n in zip(pis, nis)):
            raise ValueError(
                "Matrix should not contain same values within a single column"
            )

        S = np.zeros(nmatrix.shape[0], dtype=float)
        R = np.zeros(nmatrix.shape[0], dtype=float)
        for i in range(matrix.shape[0]):
            terms = []
            for j in range(nmatrix.shape[1]):
                d_pn = self.distance(pis[j], nis[j])
                d_pi = self.distance(pis[j], nmatrix[i, j])
                if self.distance.__name__ == "normalized_euclidean_distance":
                    terms.append(w[j] * (np.sqrt(f * d_pi) / np.sqrt(f * d_pn)))
                elif self.distance.__name__ == "normalized_hamming_distance":
                    terms.append(w[j] * ((f * d_pi) / (f * d_pn)))
                else:
                    terms.append(w[j] * (d_pi / d_pn))
            S[i] = float(np.sum(terms))
            R[i] = float(np.max(terms))
        self._log_step("S", S, "Group utility measure S")
        self._log_step("R", R, "Individual regret measure R")

        denom_s = np.max(S) - np.min(S)
        denom_r = np.max(R) - np.min(R)
        Q = self.v * ((S - np.min(S)) / denom_s if denom_s else 0) + (1 - self.v) * (
            (R - np.min(R)) / denom_r if denom_r else 0
        )
        S = np.nan_to_num(S)
        R = np.nan_to_num(R)
        Q = np.nan_to_num(Q)
        self._log_step("Q", Q, "Compromise ranking index Q")

        result = np.vstack([S, R, Q])
        self._log_step("preferences", result, "Stacked preferences (S, R, Q)")
        
        return result.astype(float)
