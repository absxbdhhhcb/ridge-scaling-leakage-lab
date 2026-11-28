"""Transparent univariate ridge regression. Intercept is never penalized.

Objective: sum((y - a - b * ((x - center) / scale))**2) + penalty*b**2.
All returned coefficients are converted back to the original x units.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Line:
    intercept: float
    slope: float

    def predict(self, x):
        return self.intercept + self.slope * np.asarray(x, dtype=float)


def vector(values):
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or result.size < 2 or not np.isfinite(result).all():
        raise ValueError("Expected a finite one-dimensional vector of length >= 2")
    return result


def fit_ridge(x, y, penalty=0.0, center=0.0, scale=1.0):
    """Fit in transformed units; report a line in original units.

    center and scale must be learned by the caller from available training data.
    Passing future-derived values deliberately breaks that information boundary.
    """
    x, y = vector(x), vector(y)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same length")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(center):
        raise ValueError("center must be finite; scale must be finite and positive")
    z = (x - center) / scale
    z_centered = z - z.mean()
    y_centered = y - y.mean()
    lzz = float(z_centered @ z_centered)
    if lzz <= 0:
        raise ValueError("Training feature must vary")
    b = float(z_centered @ y_centered) / (lzz + penalty)
    a = float(y.mean() - b * z.mean())
    return Line(intercept=a - b * center / scale, slope=b / scale)


def fit_standardized(x, y, penalty, scaler_data=None):
    """Default is safe: fit mean and population SD (ddof=0) on x only.

    scaler_data exists solely for the explicitly labeled leakage experiment.
    """
    reference = vector(x if scaler_data is None else scaler_data)
    return fit_ridge(x, y, penalty, reference.mean(), reference.std(ddof=0))


def fit_at_cutoff(x, target_next, cutoff, penalty, leak=False):
    """The public time boundary: training rows have indices strictly < cutoff.

    leak=True is an intentional negative control, never the default.
    """
    x, target_next = np.asarray(x, dtype=float), np.asarray(target_next, dtype=float)
    if x.ndim != 1 or x.shape != target_next.shape or not 2 <= cutoff < len(x):
        raise ValueError("Invalid cutoff or mismatched series lengths")
    # Do not inspect future labels for finiteness: at live prediction time they
    # can be unknown (NaN). Only the training slice is validated by the fitter.
    training_x, training_y = x[:cutoff], target_next[:cutoff]
    reference = x if leak else training_x
    return fit_standardized(training_x, training_y, penalty, reference)


def expanding_splits(n=480, first_train=160, block=80):
    """Rows j pair feature x_j with label y_(j+1).

    A model is fitted at decision time start, after observing y_start, and
    frozen for the next block. The newest training label is y_start.
    At prediction time t in that block only feature x_t is newly required.
    """
    if not (2 <= first_train < n) or block < 1:
        raise ValueError("Invalid expanding split settings")
    for start in range(first_train, n, block):
        yield np.arange(start), np.arange(start, min(start + block, n))


def simulate_series(seed, beta, n=480, change=240, ar=.7,
                    pre_sd=1., post_sd=4., noise_sd=1.):
    """Calibration, not market data: AR(1) feature and one-step linear target."""
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    previous = 0.0
    for t in range(n):
        innovation_sd = pre_sd if t < change else post_sd
        previous = ar * previous + rng.normal(0.0, innovation_sd)
        x[t] = previous
    # Element t stores y_(t+1). Innovations are independent of the entire x path.
    target_next = beta * x + rng.normal(0.0, noise_sd, n)
    return x, target_next
