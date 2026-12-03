"""
pyifdm - Multi-Criteria Decision Analysis with Intuitionistic Fuzzy Sets.
"""

from __future__ import annotations

__version__ = "1.2.0"

from . import IFS
from . import utils
from . import methods
from . import correlations
from . import weights
from . import graphs
from .step_logger import StepLogger

__all__ = [
    "IFS",
    "utils",
    "methods",
    "helpers",
    "correlations",
    "weights",
    "graphs",
    "StepLogger",
    "__version__",
]

def __getattr__(name: str):
    if name == "helpers":
        from . import helpers as _helpers

        return _helpers
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
