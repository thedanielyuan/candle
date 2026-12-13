"""Joint four-outcome barrier model with a fixed time exit.

The future high and low reveal whether each barrier was touched. They cannot
order two touches. Factor the joint likelihood into any touch, both given any,
and the upper side given exactly one. Each branch has its own regularization.
"""
import numpy as np
from scipy.special import expit


def _features(frame):
    ranges = np.log(frame[["s1", "s6", "s24", "s168", "sigma"]].to_numpy().clip(1e-8))
    activity = np.column_stack((
        ranges, frame.volume, frame.z1.abs(), frame.z4.abs(),
        frame.sess_hour_sin, frame.sess_hour_cos, frame.sess_weekend,
        frame.sess_new_york, frame.sess_london,
    ))
    signed = np.column_stack((
        np.tanh(frame[["z1", "z4", "z24"]].to_numpy()),
        frame.position, frame.flow_imbalance_1h, frame.flow_imbalance_4h,
    ))
    return activity, signed


def _design(train, test):
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-8] = 1
    return tuple(np.column_stack((np.ones(len(x)), ((x - center) / scale).clip(-4, 4)))
                 for x in (train, test))


def _odds(x, target, query, penalty):
    """Ridge logistic fit with a half-count per class at the feature center."""
    n, d = x.shape
    beta = np.zeros(d)
    rate = (target.sum() + .5) / (n + 1)
    beta[0] = np.log(rate / (1 - rate))
    ridge = np.eye(d) * penalty
    ridge[0, 0] = 0
    for _ in range(10):
        p = expit(x @ beta)
        prior = expit(beta[0])
        score = x.T @ (target - p) - ridge @ beta
        score[0] += .5 - prior
        info = x.T @ (x * (p * (1 - p))[:, None]) + ridge
        info[0, 0] += prior * (1 - prior)
        step = np.linalg.solve(info, score)
        # Limit the change in log odds on rare-event Newton steps.
        beta += step / max(1., np.abs(x @ step).max(initial=0.) / 3)
        if np.max(np.abs(step)) < 1e-6:
            break
    return expit(query @ beta)


def _ridge(x, target, penalty):
    ridge = np.eye(x.shape[1]) * penalty
    ridge[0, 0] = 0
    return np.linalg.solve(x.T @ x + ridge, x.T @ target)


def predict(train, y, test, h):
    """Return direction, mean, central 80% interval and both touch marginals."""
    (x, query), (s, signed) = (
        _design(a, b) for a, b in zip(_features(train), _features(test))
    )
    upper = y.pump.to_numpy(dtype=bool)
    lower = y.dump.to_numpy(dtype=bool)
    any_hit, single = upper | lower, upper ^ lower
    # Longer forward paths share more observations, so shrink their fits more.
    k = np.sqrt(h)
    touch = _odds(x, any_hit, query, 15 * k)
    both = _odds(x[any_hit], (upper & lower)[any_hit], query, 12 * k)
    side = _odds(s[single], upper[single], signed, 100 * k)
    double = touch * both
    one = touch * (1 - both)
    up = _odds(s, y.up.to_numpy(), signed, 1200 * k)

    # Estimate future scale from completed excursions, then fit location and
    # estimate empirical residual quantiles in common units across regimes.
    width = np.maximum((y.high - y.low).to_numpy(), 1e-6)
    scale = _ridge(x, np.log(width), 300 * k)
    train_scale = np.exp(x @ scale)
    test_scale = np.exp(query @ scale)
    move = y.move.to_numpy() / train_scale
    location = _ridge(s, move, 9000 * k)
    mean = (signed @ location) * test_scale
    lo, hi = np.quantile(move - s @ location, [.1, .9])
    return np.column_stack((
        up, mean, mean + lo * test_scale, mean + hi * test_scale,
        double + one * side, double + one * (1 - side),
    ))
