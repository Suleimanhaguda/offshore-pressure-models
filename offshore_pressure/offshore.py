"""The 59 inputs for Models 2 to 5 and the regional estimation method."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import prior_rule as prior
from .base import G
from .law import point


def features(t, extra=None):
    s = t["surface"]
    d = t["target"]
    upper = t["upper"]
    raw = point(d, s, upper, extra)
    stops = [(0, s)] + [tuple(v) for v in upper] + ([tuple(extra)] if extra else [])
    z, p = np.array(stops).T
    h = d - z[-1]
    gap = G * h
    i, j = np.triu_indices(len(z), 1)
    use = z[j] - z[i] >= 30.0
    if use.any():
        i = i[use]
        j = j[use]
    rho = (p[j] - p[i]) / (G * (z[j] - z[i]))
    pressure = p[-1]
    last = np.diff(p) / (G * np.diff(z))
    slopes = np.diff(np.log(p)) / np.diff(z)
    r = raw[7]
    gas = raw[12]
    water = 1025.0
    comp = pressure * np.expm1(np.clip(slopes[-1] * h, -0.25, 0.5)) / gap
    prop = np.clip(comp, 0, 1500) if 0 < r < 450 and 0.25 < r / (gas + 2) < 3.0 else r
    mid = np.median(rho)
    mass = pressure / (G * d)
    zspan = (z[-1] - z[1]) / d
    robust = np.median(rho[i > 0]) if np.any(i > 0) else mid
    extra_vals = [
        mid,
        robust,
        prop,
        comp,
        zspan,
        mass,
        pressure / d,
        s / (G * d),
        raw[17] / (G * d),
        last[0],
        last[-1],
        np.std(last),
        np.median(last),
        max(last) - min(last),
        np.median(slopes),
        slopes[-1],
        np.ptp(slopes),
        r - gas,
        (r - gas) / (abs(water - gas) + 1),
        (last[-1] - last[0]) / (abs(mid) + 50),
        abs(r - robust) / (abs(robust) + 50),
        last[-1] * gap / pressure,
        r / (pressure + 0.01),
        p[1] / s,
        z[1] / d,
        np.diff(z).max() / d,
        np.diff(z).min() / d,
        gas * gap,
        (water - r) * gap,
        np.ptp(rho) * gap / pressure,
        r / (mass + 1),
        abs(raw[10]) * h / d,
        pressure / (G * z[-1]),
        np.mean(last > 450),
        np.mean(last < 0),
    ]
    x = np.r_[raw, extra_vals]
    assert np.all(np.isfinite(x))
    return x


def bound(a):
    return np.clip(a, 0, 1500)


def local(X):
    return bound(X[:, 7])


def pressure(X, r):
    return X[:, 6] + G * X[:, 2] * bound(r)


def fit(X, y, groups):
    g, ix, n = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / np.sqrt(n[ix])
    a = G * X[:, 2]
    rho = bound((y - X[:, 6]) / a)
    r = local(X)
    models = {}
    for seed, label, t, k in [(1052, "shift", rho - r, 20.0), (1054, "direct", rho, 150.0)]:
        m = ExtraTreesRegressor(
            n_estimators=240,
            min_samples_leaf=5,
            max_depth=16,
            max_features=0.65,
            n_jobs=4,
            random_state=seed,
        )
        m.fit(X, np.arcsinh(t / k), sample_weight=w)
        models[label] = (m, m.apply(X), w, t)
    return models


def method_options(X, models):
    r = local(X)
    ans = dict(line=pressure(X, r))
    grid = np.arange(301) * 5.0
    hist = {}
    for label, (m, tr, w, target) in models.items():
        links = prior.weights(tr, m.apply(X), w)
        a, b = np.nonzero(links)
        rho = target[b]
        if label != "direct":
            rho = rho + r[a]
        bins = np.rint(bound(rho) / 5.0).astype(int)
        hist[label] = np.bincount(
            a * 301 + bins, weights=links[a, b], minlength=len(r) * 301
        ).reshape(len(r), 301)

    for label, edge in [("direct", 0.35), ("shift", 0.50)]:
        cdf = hist[label].cumsum(axis=1)
        low = grid[np.argmax(cdf >= edge, axis=1)]
        high = grid[np.argmax(cdf >= 1 - edge, axis=1)]
        shift = np.where(low > r, low - r, np.where(high < r, high - r, 0.0))
        shift = np.where(abs(shift) <= 2.500001, 0, shift)
        ans[label] = pressure(X, r + shift)
    return ans
