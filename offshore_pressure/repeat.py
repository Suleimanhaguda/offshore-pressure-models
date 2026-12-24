"""Model 1 at the original gauge depth and after a further measurement."""

import numpy as np

from . import (
    added,
    models,
    refine,
    transfer,
)
from . import (
    confidence as conf,
)
from . import (
    historical as history,
)
from . import (
    inputs148 as enc,
)
from .base import G


def encode(points, thin=None):
    x = [v["x"] for v in points]
    aux = [v["extra"] for v in points]
    if thin is not None:
        x = [{**v, "steps": [v["steps"][thin]]} for v in x]
        aux = [[v[thin]] for v in aux]
    view = enc.visible_features(x, aux)
    X = view["X"]
    F = np.column_stack([X, view["Z"][:, 27:]])
    a = enc.calc(X)
    phys = np.array([enc.physical(t) for t in x])
    h = a.d - a.z
    assert F.shape == (len(x), 148) and np.all(a.z <= 0.5 * a.d + 1e-7)
    return dict(
        ids=np.array([r["survey"] for r in points]),
        features=F,
        gh=G * h,
        pv=a.p,
        H=h,
        frac=a.z / a.d,
        compress=phys[:, 1],
        line=a.p + a.gap * np.clip(a.local, 0, 1500),
    )


def model(X, y, fam):
    m = models.fit(X, y, fam)
    m["state"] = refine.neighbor_state(X, y, fam)
    return m


def flag_input(m, X):
    p = models.predict(m, X)
    return conf.reliability_inputs(X, p, "layer_0"), p["layer_0"]


def half(f, z, pri):
    X = z["features"][:, :108]
    s, _ = flag_input(f["layer"], X)
    score = conf.reliability_score(f["flag"], s)
    dist = sum(transfer.dist(f["mix"][k], z, k, "full") for k in ("ratio", "slope")) * 0.5
    before = history.curves(dict(p=z["pv"], a=z["gh"]), dist)["max0.02"]
    h = history.convert(z, pri)
    fluid = history.curves(h, history.hist(f["hm"], h, "fluid"))["max0.02"]
    p = np.where(score < 0.825, fluid, before)
    return dict(score=score, before=before, half=p, line=z["line"], ratio=z["pv"] / z["H"])


def after(f, z, pri, stops, h):
    ix, t = added.more(stops, z, pri)
    dist = sum(history.hist(f["add"][k], t, k) for k in ("density", "slope")) * 0.5
    q = history.curves(t, dist)["max0.0"]
    line = history.pressure(t, t["local"])
    new = h["half"].copy()
    new[ix] = q
    ext = h["line"].copy()
    ext[ix] = line
    get = ix & (h["score"] < 0.825)
    return dict(
        use=get.astype(int),
        available=ix.astype(int),
        extra=new,
        adaptive=np.where(get, new, h["half"]),
        linemore=ext,
        linematch=np.where(get, ext, h["line"]),
    )
