"""Fit Model 1 in field groups and predict the value of a further measurement."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import offshore as ph
from . import repeat as rep
from .base import FT, PSI, G
from .physics import weight


def data(t):
    x = t["x"]
    return {
        "surface": x["surface"],
        "target": x["depth"],
        "upper": [[d * FT, p * PSI] for d, p in x["steps"]],
    }


def features(t, est, score=None):
    # All numbers at or above 50% of vertical target depth
    a = ph.point(t["target"], t["surface"], t["upper"])
    D, z, H, frac, n, s, p, L, A = a[:9]
    gas = a[12]
    line = a[17]
    slope = [
        (v - b) / ((h - h0) * G) for (h0, b), (h, v) in zip([[0.0, s]] + t["upper"], t["upper"])
    ]
    v = [
        D,
        H,
        frac,
        n,
        s,
        p,
        p / H,
        L,
        A,
        gas,
        L - A,
        max(slope) - min(slope),
        line,
        est,
        abs(est - line),
        (est - p) / (H * G),
    ]
    if score is not None:
        v.append(score)
    assert np.isfinite(v).all() and z <= D / 2 + 1.0e-7
    return v


def fit(X, y, wt):
    return ExtraTreesRegressor(
        n_estimators=500, min_samples_leaf=12, max_features=0.70, random_state=2191, n_jobs=4
    ).fit(np.array(X), np.array(y), sample_weight=np.array(wt))


def foldfit(train, pri):
    z = rep.encode(train)
    x = z["features"][:, :108]
    y = np.array([r["y"] for r in train])
    fam = np.array([r["original_family"] for r in train])
    fold = np.array([r["fold"] for r in train])
    prob = np.zeros((len(y), 119))
    oof = np.zeros(len(y))
    for j in sorted(set(fold)):
        tr = fold != j
        te = fold == j
        for key in ["family", "field", "cluster"]:
            names = np.asarray([t[key] for t in train])
            assert not set(names[te]) & set(names[tr])
        m = rep.model(x[tr], y[tr], fam[tr])
        prob[te], oof[te] = rep.flag_input(m, x[te])
    proba = rep.conf.fit_reliability(prob, abs(oof - y) <= 0.1 * y + 1.0e-11)
    base = rep.model(x, y, fam)
    w = weight(fam)
    mix = rep.transfer.fitted([z, rep.encode(train, 0), rep.encode(train, -1)], y, w, "full")
    h = rep.history.convert(z, pri)
    hm = rep.history.train_tree(
        h, y, rep.history.weight([dict(api=r["family"]) for r in train]), "fluid"
    )
    stops = np.array([r["stop"] for r in train])
    ix, t = rep.added.more(stops, z, pri)
    ww = rep.history.weight([dict(api=r["family"]) for r, yes in zip(train, ix) if yes])
    add = {k: rep.history.train_tree(t, y[ix], ww, k) for k in ["density", "slope"]}
    return dict(layer=base, flag=proba, mix=mix, hm=hm, add=add)
