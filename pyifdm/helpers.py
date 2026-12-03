# Copyright (c) 2022-2026 Jakub Więckowski & contributors
"""
Deprecated compatibility shim.

Prefer::

    from pyifdm.utils.helpers import rank, generate_ifs_matrix

or::

    from pyifdm.utils import rank, generate_ifs_matrix

This module re-exports the same symbols from ``pyifdm.utils.helpers``
and will be removed in a future major release.
"""

from __future__ import annotations

import warnings

from pyifdm.utils.helpers import generate_ifs_matrix, rank

__all__ = [
    "rank",
    "generate_ifs_matrix",
]

warnings.warn(
    "pyifdm.helpers is deprecated; import from pyifdm.utils.helpers "
    "(or pyifdm.utils) instead. This shim will be removed in a future release.",
    DeprecationWarning,
    stacklevel=2,
)
