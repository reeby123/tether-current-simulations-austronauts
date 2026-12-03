"""Small numerical helpers used across the package."""

import numpy as np


def scalar(x):
    """Scalar float from a float or a size-1 array."""
    return float(np.asarray(x, dtype=float).ravel()[0])


def trapezoid(y, x, axis=-1):
    """Trapezoid-rule integral, whichever name this numpy version uses for it."""
    fn = getattr(np, "trapezoid", None) or np.trapz
    return fn(y, x, axis=axis)
