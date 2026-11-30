# Copyright (c) 2022-2026 Jakub Więckowski & contributors

from __future__ import annotations

from typing import Callable, Optional
import numpy as np

from .base import IFMCDAMethod
from pyifdm.utils.distance import normalized_euclidean_distance

class ifTOPSIS(IFMCDAMethod):
    """Intuitionistic Fuzzy TOPSIS."""

    descending = True
    requires_mixed_types = True

    def __init__(
        self,
        distance: Callable = normalized_euclidean_distance,
        normalization: Optional[Callable] = None,
        logger=None,
    ) -> None:
        super().__init__(logger=logger)
        self.distance = distance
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

        wmatrix = np.zeros((nmatrix.shape[0], nmatrix.shape[1], 3), dtype=float)
        wmatrix[:, :, 0] = nmatrix[:, :, 0] * w[:, 0]
        wmatrix[:, :, 1] = nmatrix[:, :, 1] + w[:, 1] - nmatrix[:, :, 1] * w[:, 1]
        wmatrix[:, :, 2] = (
            1
            - nmatrix[:, :, 1]
            - w[:, 1]
            - nmatrix[:, :, 0] * w[:, 0]
            + nmatrix[:, :, 1] * w[:, 1]
        )
        self._log_step("weighted_matrix", wmatrix, "Weighted normalized matrix")

        aplus = np.zeros((matrix.shape[1], 3), dtype=float)
        aminus = np.zeros((matrix.shape[1], 3), dtype=float)
        for j in range(matrix.shape[1]):
            if types[j] == 1:
                aplus[j] = wmatrix[np.argmax(wmatrix[:, j, 0]), j]
                aminus[j] = wmatrix[np.argmin(wmatrix[:, j, 0]), j]
            else:
                aplus[j] = wmatrix[np.argmin(wmatrix[:, j, 0]), j]
                aminus[j] = wmatrix[np.argmax(wmatrix[:, j, 0]), j]
        self._log_step("positive_ideal", aplus, "Intuitionistic fuzzy positive ideal solution")
        self._log_step("negative_ideal", aminus, "Intuitionistic fuzzy negative ideal solution")

        f = 1.0
        if "normalized" in self.distance.__name__:
            f = 1 / (2 * matrix.shape[1])

        splus = np.zeros(wmatrix.shape[0], dtype=float)
        sminus = np.zeros(wmatrix.shape[0], dtype=float)
        for i in range(wmatrix.shape[0]):
            d_plus = [self.distance(wmatrix[i, idx], ap) for idx, ap in enumerate(aplus)]
            d_minus = [self.distance(wmatrix[i, idx], am) for idx, am in enumerate(aminus)]
            if self.distance.__name__ == "normalized_euclidean_distance":
                splus[i] = np.sqrt(f * np.sum(d_plus))
                sminus[i] = np.sqrt(f * np.sum(d_minus))
            elif self.distance.__name__ == "normalized_hamming_distance":
                splus[i] = f * np.sum(d_plus)
                sminus[i] = f * np.sum(d_minus)
            else:
                splus[i] = np.sum(d_plus)
                sminus[i] = np.sum(d_minus)
        self._log_step("distance_to_positive", splus, "Distance to positive ideal")
        self._log_step("distance_to_negative", sminus, "Distance to negative ideal")

        closeness = sminus / (splus + sminus)
        self._log_step("closeness_coefficient", closeness, "Relative closeness coefficient")
        
        return closeness.astype(float)