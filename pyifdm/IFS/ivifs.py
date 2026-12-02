# Copyright (c) 2026 Jakub Więckowski & contributors

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np

from .ifs import IFS

Number = Union[int, float, np.floating]
Interval = Tuple[float, float]


def _as_interval(value: Union[Number, Sequence[Number]], name: str) -> Interval:
    """Coerce a number or length-2 sequence into a validated (low, high) pair."""
    if isinstance(value, (int, float, np.floating)):
        v = float(value)
        return v, v
    seq = list(value)
    if len(seq) != 2:
        raise ValueError(f"{name} must be a number or a length-2 sequence, got {value!r}")
    low, high = float(seq[0]), float(seq[1])
    return low, high

class IVIFS:
    """
    Interval-Valued Intuitionistic Fuzzy Set.

    Parameters
    ----------
    membership :
        Membership degree as a scalar or ``(μ_L, μ_U)``.
    non_membership :
        Non-membership degree as a scalar or ``(v_L, v_U)``.
    tol :
        Numerical tolerance for axiom checks.

    Raises
    ------
    ValueError
        If interval bounds or the IVIFS axioms are violated.
    """

    __slots__ = (
        "_mu_l",
        "_mu_u",
        "_nu_l",
        "_nu_u",
    )

    def __init__(
        self,
        membership: Union[Number, Sequence[Number]],
        non_membership: Union[Number, Sequence[Number]],
        *,
        tol: float = 1e-9,
    ) -> None:
        mu_l, mu_u = _as_interval(membership, "membership")
        nu_l, nu_u = _as_interval(non_membership, "non_membership")

        for label, low, high in (
            ("μ_L", mu_l, mu_l),
            ("μ_U", mu_u, mu_u),
            ("v_L", nu_l, nu_l),
            ("v_U", nu_u, nu_u),
        ):
            if not (0.0 - tol <= low <= 1.0 + tol) or not (0.0 - tol <= high <= 1.0 + tol):
                raise ValueError(f"{label} must be in [0, 1], got {(low, high)}")

        if mu_l > mu_u + tol:
            raise ValueError(f"membership interval requires μ_L ≤ μ_U, got [{mu_l}, {mu_u}]")
        if nu_l > nu_u + tol:
            raise ValueError(f"non_membership interval requires v_L ≤ v_U, got [{nu_l}, {nu_u}]")
        if mu_u + nu_u > 1.0 + tol:
            raise ValueError(f"μ_U + v_U must be ≤ 1, got {mu_u} + {nu_u} = {mu_u + nu_u}")

        self._mu_l = min(max(mu_l, 0.0), 1.0)
        self._mu_u = min(max(mu_u, 0.0), 1.0)
        self._nu_l = min(max(nu_l, 0.0), 1.0)
        self._nu_u = min(max(nu_u, 0.0), 1.0)

    @property
    def membership(self) -> Interval:
        """Membership interval (μ_L, μ_U)."""
        return self._mu_l, self._mu_u

    @property
    def non_membership(self) -> Interval:
        """Non-membership interval (v_L, v_U)."""
        return self._nu_l, self._nu_u

    @property
    def uncertainty(self) -> Interval:
        """Hesitation interval (π_L, π_U) = (1-μ_U-v_U, 1-μ_L-v_L)."""
        pi_l = max(0.0, 1.0 - self._mu_u - self._nu_u)
        pi_u = max(0.0, 1.0 - self._mu_l - self._nu_l)
        return pi_l, pi_u

    # short aliases
    @property
    def mu(self) -> Interval:
        return self.membership

    @property
    def nu(self) -> Interval:
        return self.non_membership

    @property
    def pi(self) -> Interval:
        return self.uncertainty

    @property
    def mu_l(self) -> float:
        return self._mu_l

    @property
    def mu_u(self) -> float:
        return self._mu_u

    @property
    def nu_l(self) -> float:
        return self._nu_l

    @property
    def nu_u(self) -> float:
        return self._nu_u

    @classmethod
    def from_array(
        cls,
        arr: Sequence[Number],
        *,
        tol: float = 1e-9,
    ) -> "IVIFS":
        """
        Build from a flat sequence:

        * length 2 → ``(μ, v)`` treated as degenerate intervals
        * length 4 → ``(μ_L, μ_U, v_L, v_U)``
        """
        arr = list(arr)
        if len(arr) == 2:
            return cls(arr[0], arr[1], tol=tol)
        if len(arr) == 4:
            return cls((arr[0], arr[1]), (arr[2], arr[3]), tol=tol)
        raise ValueError(f"IVIFS array must have length 2 or 4, got length {len(arr)}")

    def to_array(self) -> np.ndarray:
        """Return ``[μ_L, μ_U, v_L, v_U]``."""
        return np.array([self._mu_l, self._mu_u, self._nu_l, self._nu_u], dtype=float)

    def to_ifs(self, method: str = "mid") -> IFS:
        """
        Project to an ordinary IFS.

        Parameters
        ----------
        method :
            ``"mid"`` - midpoints of the intervals (default),
            ``"lower"`` - (μ_L, v_U) pessimistic membership,
            ``"upper"`` - (μ_U, v_L) optimistic membership.
        """
        if method == "mid":
            mu = 0.5 * (self._mu_l + self._mu_u)
            nu = 0.5 * (self._nu_l + self._nu_u)
        elif method == "lower":
            mu, nu = self._mu_l, self._nu_u
        elif method == "upper":
            mu, nu = self._mu_u, self._nu_l
        else:
            raise ValueError("method must be 'mid', 'lower' or 'upper'")
        # guard floating-point drift
        if mu + nu > 1.0:
            s = mu + nu
            mu, nu = mu / s, nu / s
        return IFS(mu, nu)

    def __repr__(self) -> str:
        return (
            f"IVIFS(mu=[{self._mu_l:.6g}, {self._mu_u:.6g}], "
            f"nu=[{self._nu_l:.6g}, {self._nu_u:.6g}])"
        )

    def __str__(self) -> str:
        pi_l, pi_u = self.uncertainty
        return (
            f"Membership: [{self._mu_l:.6g}, {self._mu_u:.6g}], "
            f"Non-membership: [{self._nu_l:.6g}, {self._nu_u:.6g}], "
            f"Uncertainty: [{pi_l:.6g}, {pi_u:.6g}]"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IVIFS):
            return NotImplemented
        return (
            abs(self._mu_l - other._mu_l) < 1e-9
            and abs(self._mu_u - other._mu_u) < 1e-9
            and abs(self._nu_l - other._nu_l) < 1e-9
            and abs(self._nu_u - other._nu_u) < 1e-9
        )

    def __hash__(self) -> int:
        return hash(
            (
                round(self._mu_l, 9),
                round(self._mu_u, 9),
                round(self._nu_l, 9),
                round(self._nu_u, 9),
            )
        )

    def __and__(self, other: "IVIFS") -> "IVIFS":
        """Intersection: μ = min, v = max (interval-wise)."""
        if not isinstance(other, IVIFS):
            return NotImplemented
        return IVIFS(
            (min(self._mu_l, other._mu_l), min(self._mu_u, other._mu_u)),
            (max(self._nu_l, other._nu_l), max(self._nu_u, other._nu_u)),
        )

    def __or__(self, other: "IVIFS") -> "IVIFS":
        """Union: μ = max, v = min (interval-wise)."""
        if not isinstance(other, IVIFS):
            return NotImplemented
        return IVIFS(
            (max(self._mu_l, other._mu_l), max(self._mu_u, other._mu_u)),
            (min(self._nu_l, other._nu_l), min(self._nu_u, other._nu_u)),
        )

    def __invert__(self) -> "IVIFS":
        """Complement: swap membership and non-membership intervals."""
        return IVIFS(
            (self._nu_l, self._nu_u),
            (self._mu_l, self._mu_u),
        )

    def __add__(self, other: "IVIFS") -> "IVIFS":
        if not isinstance(other, IVIFS):
            return NotImplemented
        mu_l = self._mu_l + other._mu_l - self._mu_l * other._mu_l
        mu_u = self._mu_u + other._mu_u - self._mu_u * other._mu_u
        nu_l = self._nu_l * other._nu_l
        nu_u = self._nu_u * other._nu_u
        return IVIFS((mu_l, mu_u), (nu_l, nu_u))

    def __mul__(self, other: "IVIFS") -> "IVIFS":
        if not isinstance(other, IVIFS):
            return NotImplemented
        mu_l = self._mu_l * other._mu_l
        mu_u = self._mu_u * other._mu_u
        nu_l = self._nu_l + other._nu_l - self._nu_l * other._nu_l
        nu_u = self._nu_u + other._nu_u - self._nu_u * other._nu_u
        return IVIFS((mu_l, mu_u), (nu_l, nu_u))

    def __pow__(self, y: Number) -> "IVIFS":
        y = float(y)
        if y <= 0:
            raise ValueError("Power must be greater than 0")
        mu_l = self._mu_l ** y
        mu_u = self._mu_u ** y
        nu_l = 1.0 - (1.0 - self._nu_l) ** y
        nu_u = 1.0 - (1.0 - self._nu_u) ** y
        return IVIFS((mu_l, mu_u), (nu_l, nu_u))

    def score(self) -> float:
        """
        Xu score function:

            S = (μ_L + μ_U - v_L - v_U) / 2
        """
        return 0.5 * (self._mu_l + self._mu_u - self._nu_l - self._nu_u)

    def accuracy(self) -> float:
        """
        Xu accuracy function:

            H = (μ_L + μ_U + v_L + v_U) / 2
        """
        return 0.5 * (self._mu_l + self._mu_u + self._nu_l + self._nu_u)

    def dominance(self, other: "IVIFS") -> bool:
        """
        Interval dominance: this dominates ``other`` when membership is
        component-wise ≥ and non-membership is component-wise ≤.
        """
        if not isinstance(other, IVIFS):
            raise TypeError("other must be an IVIFS instance")
        eps = 1e-12
        return (
            self._mu_l + eps >= other._mu_l
            and self._mu_u + eps >= other._mu_u
            and self._nu_l <= other._nu_l + eps
            and self._nu_u <= other._nu_u + eps
        )


def ivifs(
    membership: Union[Number, Sequence[Number]],
    non_membership: Union[Number, Sequence[Number]],
) -> IVIFS:
    """Shorthand constructor for :class:`IVIFS`."""
    return IVIFS(membership, non_membership)
