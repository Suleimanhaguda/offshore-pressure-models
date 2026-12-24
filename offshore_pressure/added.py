"""Describe a single measurement between 65% and 85% of target depth."""

import numpy as np

from .base import G, pick
from .historical import convert


def more(k, z, histories):
    r = k
    assert len(r) == len(z["ids"])
    ix = r[:, 0] > 0
    t = convert(pick(z, ix), histories, "history")
    p = t["p"]
    d = t["d"]
    z0 = d - t["a"] / G
    v = r[ix, 1]
    h = r[ix, 0]
    a = G * (d - h)
    assert np.all((h / d >= 0.65 - 1.0e-7) & (h / d <= 0.85 + 1.0e-7))
    slope = (v - p) / (G * (h - z0))
    x = np.column_stack(
        [
            t["x"],
            h,
            h / d,
            v,
            h - z0,
            v - p,
            v / p,
            v / a,
            slope,
            slope - t["local"],
            (v - p) / t["a"],
            (v - p) / (v + 0.01),
            a,
            (v + a * np.clip(slope, 0, 1500)) / (G * d),
            v / (G * h),
        ]
    )
    return ix, dict(x=x, p=v, d=d, a=a, local=np.clip(slope, 0.0, 1500.0), ids=t["ids"])
