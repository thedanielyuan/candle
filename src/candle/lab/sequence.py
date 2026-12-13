"""Small shared temporal MLP fitted from scratch at each forecast origin."""

import numpy as np
import pandas as pd
from scipy.special import expit


def _inputs(frame: pd.DataFrame, context: list[str]) -> np.ndarray:
    # Reconstruct disjoint lag blocks from each row alone. Test origins can be
    # hours apart, out of order, or a single live close.
    returns = frame[["r1", "r4", "r24", "r168"]].to_numpy(dtype=float)
    ranges = frame[["s1", "s6", "s24", "s168"]].to_numpy(dtype=float)
    sigma = frame[["sigma"]].to_numpy(dtype=float).clip(min=1e-8)
    shocks = np.diff(returns, prepend=0.0, axis=1) / (sigma * np.sqrt([1, 3, 20, 144]))
    totals = ranges * [1, 6, 24, 168]
    widths = np.diff(totals, prepend=0.0, axis=1) / [1, 5, 18, 144]
    return np.column_stack((
        shocks, np.abs(shocks), np.log(widths.clip(min=1e-8)), np.log(sigma),
        frame[context].to_numpy(dtype=float),
    ))


def _fit(x: np.ndarray, labels: np.ndarray, h: int) -> tuple[np.ndarray, ...]:
    """Full-batch Adam on binary log loss, squared error and two pinball losses."""
    n, d = x.shape
    rng = np.random.default_rng(71)
    base = (labels[:, :3].sum(axis=0) + 0.5) / (n + 1)
    move = labels[:, 3]
    bias = np.r_[np.log(base / (1 - base)), move.mean(), np.quantile(move, [.1, .9])]
    # A shared hidden layer captures nonlinear interactions between lag blocks.
    # The skip path preserves simple responses to changes in activity.
    weights = [
        (rng.standard_normal((d, 12)) / np.sqrt(d)).astype("f"),
        np.zeros((12, 6), dtype="f"),
        np.zeros((d, 6), dtype="f"),
        bias.astype("f"),
    ]
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    # Shrink the noisy direction and drift heads most, especially as more
    # training outcomes overlap at longer horizons.
    ridge = np.array([.20, .008, .008, .80, .02, .02], dtype="f") * h ** .25
    for step in range(1, 49):
        hidden, heads, skip, intercept = weights
        z = np.tanh(x @ hidden)
        error = z @ heads + x @ skip + intercept
        expit(error[:, :3], out=error[:, :3])
        error[:, :4] -= labels
        error[:, 4:] = (error[:, 4:] > labels[:, 3:4]) - np.array([.1, .9], dtype="f")
        error /= n
        gradients = (
            x.T @ ((error @ heads.T) * (1 - z * z)) + .001 * hidden,
            z.T @ error + ridge * heads,
            x.T @ error + ridge * skip,
            error.sum(axis=0),
        )
        rate = .015 * np.sqrt(1 - .999 ** step) / (1 - .9 ** step)
        for w, m, v, grad in zip(weights, first, second, gradients):
            m[:] = .9 * m + .1 * grad
            v[:] = .999 * v + .001 * grad ** 2
            w -= rate * m / (np.sqrt(v) + 1e-8)
    return tuple(w.astype(float) for w in weights)


def predict(train: pd.DataFrame, y: pd.DataFrame, test: pd.DataFrame, h: int) -> np.ndarray:
    """Return up odds, expected return, central 80% range and two touch odds."""
    context = [c for c in train if c in ("volume", "position") or c.startswith(("flow_", "sess_"))]
    a = _inputs(train, context)
    center, spread = a.mean(axis=0), a.std(axis=0).clip(min=1e-6)
    x = ((a - center) / spread).clip(-5, 5).astype("f")
    labels = y[["up", "pump", "dump", "move"]].to_numpy(dtype=float, copy=True)
    scale = max(labels[:, 3].std(), 1e-8)
    labels[:, 3] /= scale
    hidden, heads, skip, bias = _fit(x, labels.astype("f"), h)
    t = ((_inputs(test, context) - center) / spread).clip(-5, 5)
    out = np.tanh(t @ hidden) @ heads + t @ skip + bias
    out[:, :3] = expit(out[:, :3])
    out[:, 3:] *= scale
    out[:, 4:] = np.sort(out[:, 4:], axis=1)
    return out[:, [0, 3, 4, 5, 1, 2]]
