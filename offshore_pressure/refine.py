"""Estimate reference pressure from the distributions of nearby training points."""

import numpy as np

from .models import gaussian_filter1d
from .physics import calc, physical, response


def reference(X):
    a = calc(X)
    # A light reference based on the measured pressure trend, kept near the gas reference.
    # A heavy reference uses an observed steep slope if visible, otherwise 1025.
    dry = 0.65 * a.gas + 0.35 * np.clip(a.rate, 0.45 * a.gas, 1.6 * a.gas)
    wet = np.where(a.last > 600, 0.55 * 1025 + 0.45 * np.clip(a.last, 700, 1150), 1025)
    return dry, wet


def neighbor_state(A, y, fam):
    a = calc(A)
    rho = np.clip(response(a, y), 0, 1500)
    dry, wet = reference(A)
    return (rho - dry) / (wet - dry)


def density_prob(B, data, weights):
    b = calc(B)
    raw = np.rint(data["r"] / 5).astype(int)
    dry, wet = reference(B)
    raw_prob = np.array([np.bincount(raw, weights=z, minlength=301) for z in weights])
    adj_prob = np.array(
        [
            np.bincount(
                np.rint(np.clip(u + (1025 - u) * data["mix"], 0, 1500) / 5).astype(int),
                weights=z,
                minlength=301,
            )
            for z, u in zip(weights, b.gas)
        ]
    )
    contrast = np.array(
        [
            np.bincount(
                np.rint(np.clip(u + (v - u) * data["state"], 0, 1500) / 5).astype(int),
                weights=z,
                minlength=301,
            )
            for z, u, v in zip(weights, dry, wet)
        ]
    )
    return raw_prob, adj_prob, contrast


def integrate(b, prob, smooth):
    grid = np.arange(301) * 5.0
    p = gaussian_filter1d(prob, smooth, axis=1, mode="reflect")
    cdf = p.cumsum(1)

    # Convert both ends of the 10% window back to density. Interpolate continuously.
    def value_at(div):
        idx = np.clip(
            ((b.size[:, None] + grid[None, :]) / div - b.size[:, None]) / 5 + 0.5, 0, len(grid)
        )
        c = np.column_stack([np.zeros(len(p)), cdf, np.ones(len(p))])
        j = np.floor(idx).astype(int)
        return np.take_along_axis(c, j, 1) * (j + 1 - idx) + np.take_along_axis(c, j + 1, 1) * (
            idx - j
        )

    pass_prob = value_at(0.9) - value_at(1.1)
    u = (p * grid).cumsum(1)
    mae = b.gap[:, None] * ((2 * cdf - 1) * grid - 2 * u + u[:, -1, None])
    assert mae.min() >= -1e-8
    return pass_prob, mae


def refined(B, data, w):
    b = calc(B)
    r, t, s = density_prob(B, data, w)
    grid = np.arange(301) * 5.0
    out = {}
    for name, p in [
        ("standard", 0.5 * (r + t)),
        ("layer", 0.25 * r + 0.25 * t + 0.5 * s),
        ("light", 0.3 * t + 0.7 * s),
    ]:
        hit, cost = integrate(b, p, 3.0)
        for penalty in [0.0, 0.025, 0.06, 0.12]:
            winner = (hit - penalty * cost).argmax(1)
            out[name + "_" + str(int(penalty * 1000))] = physical(b, grid[winner])
    return out
