"""Build the 148 inputs used when pressure measurements stop at 50% of target depth."""

import numpy as np

from .base import FT, PSI, G
from .physics import calc, matrix, names


def linefit(z, p):
    x = z - z.mean()
    return float(np.dot(x, p) / np.dot(x, x)) * 1000


def visible_features(cases, extras):
    X = matrix(cases)
    a = calc(X)
    more = []
    for i, (c, extra) in enumerate(zip(cases, extras)):
        z, p = np.array(c["steps"], dtype=float).T
        z *= FT
        p *= PSI
        path, n, q0, q1 = np.array(extra, dtype=float).T
        path *= FT
        assert len(z) == len(path) and max(z) <= 0.5 * c["depth"] + 1.0e-7
        d = c["depth"]
        h = d - z[-1]
        md = c["md"]
        dz = np.diff(z)
        dp = np.diff(p)
        dm = np.diff(path)
        spread = (q1 - q0) * PSI
        inc = dp / (G * dz) if len(z) > 1 else np.array([a.local[i]])
        u = (np.diff(np.log(p)) / dz) if len(z) > 1 else np.array([0.0])

        def end(v):
            return v[-1] if len(v) else 0.0

        raw = linefit(z, p) / (1000 * G) if len(z) > 1 else a.gas[i]
        span = (z[-1] - z[0]) / d
        trust = min(1.0, span / 0.17)
        # Smooth the noisiest short segments toward a light column.
        near = 0.6 * np.median(inc[-2:]) + 0.4 * raw
        ref = np.clip(trust * near + (1 - trust) * a.gas[i], 0, 1450)
        dist = np.clip(inc, -300, 1600)
        dh = md - path[-1]
        m0 = path[-1] - z[-1]
        r = [
            ref,
            raw,
            near,
            span,
            p[-1] / (G * h),
            p[-1] / (G * d),
            p[0] / (G * d),
            p[-1] / d,
            np.log(p[-1] / p[0]),
            np.mean(dist),
            np.std(dist),
            np.median(dist),
            np.ptp(dist),
            dist[-1] - dist[0],
            dist[-1] - np.mean(dist),
            np.median(u),
            np.std(u),
            u[-1] - u[0],
            p[0] / c["surface"],
            path[-1],
            path[-1] / md,
            dh,
            m0 / d,
            (z[-1] - z[0]) / (path[-1] - path[0] + 0.01),
            h / max(dh, 1),
            end(dz) / max(end(dm), 0.01),
            end(dm) / md,
            end(dm) / max(dh, 1),
            (dm[0] / md if len(dm) else 0.0),
            (end(dm) / max(dm[0], 0.1) if len(dm) else 0.0),
            end(dz) / max(h, 1),
            end(dz) / max(z[-1], 1),
            np.mean(n > 1),
            spread.max(),
            spread.mean(),
            spread[-1] - spread[0],
            np.max(spread / p),
            ref * a.gap[i] / p[-1],
            a.gas[i] * a.gap[i] / p[-1],
            ref / max(a.gas[i], 1),
        ]
        more.append(r)
    # No production information used to predict missing production.
    extra = np.array(more)
    take = "depth path_ratio water lat lon hours surface top_gradient z p fraction gap whole local typical curve count log_local first_z head_delta slope_fit fit_sse curvature log_fit room_under_water last_den gas_effective".split()
    Z = np.column_stack([X[:, [names.index(k) for k in take]], extra])
    assert np.isfinite(Z).all()
    prior = np.array(
        [
            [
                float(c["prior"]["months"]),
                float(c["prior"]["days"]),
                float(c["prior"]["product"] == "Gas"),
                float(c["prior"]["product"] == "Oil"),
            ]
            for c in cases
        ]
    )
    return dict(X=X, Z=Z, prior=prior, rates=X[:, 13:16], ref=extra[:, 0])


def clip(y):
    return np.clip(y, 0.0, 1500.0)


def physical(c):
    z = np.array([v[0] * FT for v in c["steps"]])
    p = np.array([v[1] * PSI for v in c["steps"]])
    last = p[-1]
    h = c["depth"] - z[-1]
    if z[-1] - z[0] < 30:
        z = np.r_[0.0, z]
        p = np.r_[c["surface"], p]
    i, j = np.triu_indices(len(z), 1)
    keep = z[j] - z[i] >= 30
    if not keep.any():
        i, j = np.array([0]), np.array([len(z) - 1])
    else:
        i, j = i[keep], j[keep]
    rho = (p[j] - p[i]) / (G * (z[j] - z[i]))
    robust = last + G * h * clip(np.median(rho))
    prior = c["prior"]
    o, w = map(float, [prior["oil"], prior["water_prod"]])
    liquid = 820 + 210 * (w / (0.1 + w + o) if int(prior["months"]) else 0.5)
    k = 9.80665 * 0.020 / (8.314462618 * 330 * 0.9)
    gas = k * (p[j] + p[i]) / (2 * G)
    usable = liquid - gas > 1.0e-8
    if usable.any():
        L = np.clip(np.median((rho[usable] - gas[usable]) / (liquid - gas[usable])), 0, 1)
    else:
        L = 1.0
    a = (1 - L) * k
    rise = (last * a + L * G * liquid) * (np.expm1(a * h) / a if a > 1.0e-12 else h)
    mix = last + G * h * clip(rise / (G * h))
    return [robust, mix, L]
