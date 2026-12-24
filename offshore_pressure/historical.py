"""Add production and test history, then convert the density distribution to pressure."""

from collections import Counter

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from sklearn.ensemble import ExtraTreesRegressor

from .base import PSI, G

GRID = np.arange(301) * 5.0


def convert(z, history, scope="history"):
    f = z["features"]
    p = z["pv"]
    d = f[:, 0]
    h = z["H"]
    a = z["gh"]
    surface = f[:, 7]
    slope = np.clip(f[:, 24], 0.0, 1500.0)
    k = 9.80665 * 0.020 / (8.314462618 * 330 * 0.9)
    light = np.clip(p * np.expm1(k * h) / a, 5, 550)
    watercut = np.where(f[:, 13] + f[:, 15] > 0, f[:, 15] / (f[:, 13] + f[:, 15] + 0.1), 0.5)
    liq = 820 + 210 * watercut
    base = [
        np.nan_to_num(f, nan=-100.0),
        p / (G * d),
        surface / (G * d),
        p / a,
        surface / a,
        h / d,
        light,
        liq,
        p * np.exp(k * h) / (G * d),
        p / (G * d * 1025),
        slope - light,
        (slope - light) / (liq - light),
        (z["line"] - p) / a,
        z["line"] / (G * d),
        z["compress"] / (G * d),
        p + liq * a,
        f[:, 6] / d,
    ]
    if scope == "history":
        hist = [history[s] for s in z["ids"]]
        past = {key: np.array([r[key] for r in hist]) for key in hist[0]}
        base.extend(past.values())
        wc = np.where(
            past["last_wc"] >= 0,
            past["last_wc"],
            np.where(past["long_m_wc"] >= 0, past["long_m_wc"], watercut),
        )
        oilgrav = past["oil_grav"]
        orho = np.where(oilgrav > 0, 141500 / (131.5 + oilgrav), 820.0)
        liq = orho * (1 - wc) + 1030.0 * wc
        mw = np.where(past["gas_grav"] > 0, past["gas_grav"] * 0.02897, 0.020)
        light = np.clip(p * np.expm1(k * h * mw / 0.020) / a, 5, 550)
        base += [wc, orho, liq, light, (slope - light) / (liq - light), p + liq * a]
        for key in ["last_flow", "last_si", "mean_flow"]:
            u = past[key] * PSI
            base.extend(
                [
                    np.where(u > 0, x, -1.0)
                    for x in [
                        u / surface,
                        (u - surface) / a,
                        u / (G * d),
                        u / (p + 0.01),
                        u - surface,
                    ]
                ]
            )
        for key in ["last_", "last_m_", "long_m_"]:
            ratio = past[key + "gl"]
            gasvol = np.maximum(0, ratio) * 0.101325 * 178 / (0.1 + p)
            gv = gasvol / (1 + gasvol)
            base.extend(
                [np.where(ratio >= 0, x, -1) for x in [gv, gv * light + (1.0 - gv) * liq]]
            )
    assert np.all(liq - light > 0)
    return dict(
        x=np.nan_to_num(np.column_stack(base), nan=-100.0),
        p=p,
        a=a,
        d=d,
        ids=z["ids"],
        gas=light,
        liquid=liq,
        local=slope,
    )


def anchor(t, kind):
    p, a = t["p"], t["a"]
    if kind == "fluid":
        return t["gas"], t["liquid"] - t["gas"]
    if kind == "slope":
        return t["local"], np.ones(len(a))
    if kind == "depth":
        return -p / a, G * t["d"] / a
    if kind == "density":
        return np.zeros(len(a)), np.ones(len(a))
    raise ValueError(kind)


def target(t, y):
    return np.clip((y - t["p"]) / t["a"], 0.0, 1500.0)


def pressure(t, rho):
    return t["p"] + t["a"] * np.clip(rho, 0.0, 1500.0)


def weight(meta):
    freq = Counter(v["api"][:10] for v in meta)
    w = np.array([1 / freq[v["api"][:10]] for v in meta])
    return w / w.mean()


def train_tree(t, y, w, kind):
    x = t["x"]
    r0, scale = anchor(t, kind)
    r = (target(t, y) - r0) / scale
    mod = ExtraTreesRegressor(
        n_estimators=240, min_samples_leaf=5, max_features=0.65, n_jobs=5, random_state=21216
    )
    mod.fit(x, r, sample_weight=w)
    leaf = mod.apply(x)
    return (mod, leaf, r, w)


def hist(model, t, kind):
    mod, leaf, v, w = model
    n, k = leaf.shape
    offset = np.r_[0, (leaf.max(0) + 1).cumsum()[:-1]]
    rows = (leaf + offset).ravel()
    count = np.bincount(rows, weights=np.repeat(w, k), minlength=int((leaf.max(0) + 1).sum()))
    idx = csr_matrix(
        (np.repeat(w, k) / count[rows], (rows, np.repeat(np.arange(n), k))),
        shape=(len(count), n),
    )
    ids = mod.apply(t["x"]) + offset
    ref, scale = anchor(t, kind)
    res = np.zeros((len(ids), len(GRID)))
    for i in range(0, len(ids), 100):
        sub = ids[i : i + 100]
        m = len(sub)
        sel = csr_matrix(
            (np.full(sub.size, 1.0 / k), sub.ravel(), np.arange(m + 1) * k),
            shape=(m, len(count)),
        )
        links = (sel @ idx).tocoo()
        j = i + links.row
        val = ref[j] + scale[j] * v[links.col]
        col = np.rint(np.clip(val, 0, 1500) / 5).astype(int)
        res[i : i + m] = np.bincount(
            301 * links.row + col, weights=links.data, minlength=m * 301
        ).reshape(m, 301)
    assert np.allclose(1.0, res.sum(1))
    return res


def curves(t, h):
    assert np.allclose(1, h.sum(1))
    iq = (np.cumsum(h, axis=1) >= 0.5).argmax(1)
    m = pressure(t, GRID[iq])
    p = t["p"][:, None]
    a = t["a"][:, None]
    q = p + a * GRID
    smooth = gaussian_filter1d(h, 3.0, axis=1, mode="reflect")
    cp = np.column_stack((np.zeros(len(q)), smooth.cumsum(1)))

    def prob(div):
        u = np.clip((q / div - p) / a / 5 + 0.5, 0, 301)
        j = np.minimum(u.astype(int), 300)
        i = np.arange(len(u))[:, None]
        return cp[i, j] + (u - j) * smooth[i, j]

    mass = prob(0.90) - prob(1.10)
    ans = {"median": m}
    for penalty in [0.0, 0.02, 0.05, 0.10]:
        v = mass - penalty * abs(q - m[:, None])
        ans["max" + str(penalty)] = q[np.arange(len(q)), v.argmax(1)]
    return ans
