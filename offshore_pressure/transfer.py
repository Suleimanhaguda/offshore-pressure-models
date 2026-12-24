"""Model 1 uses density relative to gas and liquid and a correction to the local gradient."""

import numpy as np
from scipy.sparse import csr_matrix

from . import compare as c

grid = np.arange(0.0, 1501, 5)


def vars_for(z, scope):
    x = c.features(z)
    if scope == "portable":
        # Only depth, pressure, geometry, gradients and physical changes based on upper readings.
        x = x[:, [0, 1, 2, 7, 8, *range(19, 41), *range(56, 140), *range(145, 148)]]
    assert np.isfinite(x).all()
    return x


def base(z, kind):
    n = len(z["ids"])
    v = z["features"]
    if kind == "plain":
        return np.zeros(n), np.ones(n)
    if kind == "ratio":
        k0 = 9.80665 * 0.02 / (8.314462618 * 330 * 0.9)
        rho = np.clip(z["pv"] * np.expm1(k0 * z["H"]) / z["gh"], 5.0, 550.0)
        return rho, 1025.0 - rho
    return np.clip(v[:, 24], 0.0, 1500.0), np.ones(n)


def fitted(data, y, w, scope, original=None):
    x = np.vstack([vars_for(z, scope) for z in data])
    d = np.clip(np.concatenate([(y - z["pv"]) / z["gh"] for z in data]), 0, 1500)
    wt = np.hstack([0.5 * w, 0.25 * w, 0.25 * w])
    models = {}
    for kind in ("plain", "ratio", "slope"):
        a, b = [np.hstack(v) for v in zip(*(base(z, kind) for z in data))]
        t = (d - a) / b
        if original is not None and kind == "plain":
            mod, leaves, weight, den = original
            assert np.allclose(d, den) and np.allclose(wt, weight)
            assert np.array_equal(mod.apply(x), leaves)
            models[kind] = original
            continue
        mod = c.trees().fit(x, t, sample_weight=wt)
        models[kind] = (mod, mod.apply(x), wt, t)
    return models


def dist(model, z, kind, scope):
    trees, leaves, w, t = model
    n, k = leaves.shape
    offset = np.r_[0, (leaves.max(0) + 1).cumsum()[:-1]]
    rows = (leaves + offset).ravel()
    count = np.bincount(rows, weights=np.repeat(w, k), minlength=int((leaves.max(0) + 1).sum()))
    leaf = csr_matrix(
        (np.repeat(w, k) / count[rows], (rows, np.repeat(np.arange(n), k))),
        shape=(len(count), n),
    )
    ids = trees.apply(vars_for(z, scope)) + offset
    ref, scale = base(z, kind)
    out = np.zeros((len(ids), len(grid)))
    for i in range(0, len(ids), 100):
        sub = ids[i : i + 100]
        nrow = len(sub)
        sel = csr_matrix(
            (np.full(sub.size, 1.0 / k), sub.ravel(), np.arange(nrow + 1) * k),
            shape=(nrow, len(count)),
        )
        links = (sel @ leaf).tocoo()
        j = i + links.row
        val = ref[j] + scale[j] * t[links.col]
        col = np.rint(np.clip(val, 0, 1500) / 5).astype(int)
        out[i : i + nrow] = np.bincount(
            301 * links.row + col, weights=links.data, minlength=nrow * 301
        ).reshape(nrow, 301)
    assert np.allclose(1.0, out.sum(1))
    return out
