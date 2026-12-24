"""Convert field units and compute the pressure and fluid properties used in Model 1."""

import math
from collections import Counter
from statistics import median
from types import SimpleNamespace as NS

import numpy as np

from .base import FT, PSI, G

prior_keys = "months days oil gas water_prod product".split()

oldnames = "depth path path_ratio water lat lon hours surface top_gradient months days oil_well gas_well oil_day gas_day water_day gas_liquid water_fraction gas_oil z p fraction gap whole local typical p_ratio rise curve segment count log_whole log_local linear_rise relative_p".split()

features = "scaled_gap visible_gradient bottom_ratio extra_for_water slope_mix shallow_radius oil_fraction liquid_daily water_gas oil_gas gas_depth oil_depth water_depth gas_static daily_gas_weight apparent_liquid liquid_share nonwater oil_rate_per_P gas_rate_per_P water_rate_per_P".split()

shapenames = "first_p first_z head_delta start_rate first_whole first_third last_pair first_pair last_first mean_slope slope_range median_pair log_rate rate_max rate_min long_rate delta_log early_rate late_rate log_change last_den last_dry slope_change tail_length length_ratio max_gap first_gap slope_fit fit_sse curvature fit_at_end fit_final_density log_fit dry_rise dry_pressure wet_rise wet_pressure wet_fraction water_static static_head room_under_water density_scale ratio_gas ratio_dry slope_water local_water gas_effective wet_effective liquid_indicator dry_indicator transition indicator_length".split()


def oldrow(r):
    assert set(r) == set("depth md water lat lon hours surface prior steps".split())
    d, md, water, lat, lon, hours, s = [
        float(r[k]) for k in ("depth", "md", "water", "lat", "lon", "hours", "surface")
    ]
    assert d > 0 and s > 0 and set(r["prior"]) == set(prior_keys)
    prod = r["prior"]
    o, g, w, days, months = [
        float(prod[k]) for k in ("oil", "gas", "water_prod", "days", "months")
    ]
    base = [
        d,
        md,
        md / d,
        water,
        lat,
        lon,
        hours,
        s,
        s / d,
        months,
        days,
        int(prod["product"] == "Oil"),
        int(prod["product"] == "Gas"),
    ]
    if months:
        base.extend(
            [o / days, g / days, w / days, g / (o + w + 0.1), w / (w + o + 0.1), g / (o + 0.1)]
        )
    else:
        base.extend([float("nan")] * 6)
    pts = [(0.0, s)] + [(z * FT, p * PSI) for z, p in r["steps"]]
    assert all(
        0 < b <= 0.5 * d + 1.0e-7 and a < b and q > 0 for (a, _), (b, q) in zip(pts, pts[1:])
    )
    z, p = pts[-1]
    j = max(i for i, (a, b) in enumerate(pts) if a <= z - min(z, max(100.0, 0.25 * z)) + 1e-7)
    prev, pp = pts[j]
    den = (p - s) / (G * z)
    local = (p - pp) / (G * (z - prev))
    inc = [
        (b2 - b1) / (G * (a2 - a1)) for (a1, b1), (a2, b2) in zip(pts, pts[1:]) if a2 - a1 >= 75
    ]
    mid = median(inc) if inc else den
    top = p / (s + 0.001)
    base.extend(
        [
            z,
            p,
            z / d,
            d - z,
            den,
            local,
            mid,
            top,
            p - s,
            local - den,
            z - prev,
            len(pts) - 1,
            math.log(top) / z,
            math.log(p / pp) / (z - prev),
            local * (d - z) * G,
            p / d,
        ]
    )
    assert len(base) == len(oldnames)
    return base, pts[1:]


def clip(v, a=0.0, b=1500.0):
    return max(a, min(b, v))


def row(r):
    t, pts = oldrow(r)
    d, md, _, water, lat, lon, hours, s = t[:8]
    z, p, _, gap, den, local, mid = t[19:26]
    elev = G * gap
    size = p / elev
    # A constant log-pressure gradient is one possible light-column reference.
    # Use it as a feature, never as a measured fluid property.
    k = 9.80665 * 0.020 / (8.314462618 * 330 * 0.9)
    dry = (p * math.expm1(k * gap)) / elev
    gasref = clip(dry, 5, 550)
    oils, gas, wats = t[13:16]
    tau = oils + wats
    extra = [
        size,
        p / z,
        p / (G * d),
        p + 1000 * elev,
        local / size,
        z / gap,
        oils / (0.01 + tau),
        tau,
        wats / (gas + 1),
        oils / (gas + 1),
        gas / d,
        oils / d,
        wats / d,
        gas / p,
        gas / (0.01 + tau) / p,
        tau / (0.01 + gas) * p,
        tau / (tau + gas * 3 / (p + 0.1) + 0.01),
        gas / (1 + wats),
        oils / p,
        gas / p,
        wats / p,
    ]
    assert len(extra) == len(features)
    f, q = pts[0]
    u, v = pts[-2] if len(pts) >= 2 else (0.0, s)
    intervals = [
        (b - a, (r - l) / (G * (b - a)), math.log(r / l) / (b - a))
        for (a, l), (b, r) in zip(pts, pts[1:])
        if b - a >= 30
    ]
    if not intervals:
        intervals = [(z, den, math.log(p / s) / z)]
    dz, sl, lr = zip(*intervals)
    long = (p - q) / (G * (z - f)) if z - f >= 30 else den
    kk = math.log(p / q) / (z - f) if z - f >= 30 else math.log(p / s) / z
    m = max(1, len(dz) // 2)
    l0 = median(lr[:m])
    ln = median(lr[-m:])
    # Least-squares trend in pressure and in log pressure. Ignore the surface offset
    # when there are at least two separated stops down the hole.
    fitpts = pts if z - f >= 30 else [(0.0, s)] + pts
    zm = sum(a for a, b in fitpts) / len(fitpts)
    pm = sum(b for a, b in fitpts) / len(fitpts)
    ss = sum((a - zm) ** 2 for a, b in fitpts)
    slope = sum((a - zm) * (b - pm) for a, b in fitpts) / ss
    lfit = sum((a - zm) * math.log(b) for a, b in fitpts) / ss
    sse = math.sqrt(sum((b - pm - slope * (a - zm)) ** 2 for a, b in fitpts) / len(fitpts))
    wet = clip(0.5 * max(sl) + 0.5 * 1000, 700, 1120)
    rise = clip(size * math.expm1(clip(kk * gap, -1.0, 2.0)), 0, 1500)
    blend = clip((sl[-1] - gasref) / (wet - gasref), 0.0, 1.0)
    shape = [
        q,
        f,
        q - s,
        (q - s) / f,
        long,
        sl[0] / q,
        (p - v) / (G * (z - u)),
        sl[0],
        sl[-1] - sl[0],
        sum(sl) / len(sl),
        max(sl) - min(sl),
        median(sl),
        kk,
        max(lr),
        min(lr),
        rise,
        ln - l0,
        l0,
        ln,
        lr[-1] - lr[0],
        sl[-1],
        sl[-1] / p,
        sl[-1] - median(sl),
        z - u,
        dz[-1] / dz[0],
        max(dz),
        dz[0],
        slope / G,
        sse,
        (p - pm - slope * (z - zm)) / p,
        pm + slope * (d - zm),
        slope / G / size,
        lfit,
        dry,
        p + dry * elev,
        wet,
        p + wet * elev,
        blend,
        1000 * G * d,
        1000 * G * d - p,
        (1000 * G * d - p) / elev,
        1000 / size,
        sl[-1] / gasref,
        long / gasref,
        long / 1000,
        local / 1000,
        gasref,
        (1.0 - blend) * gasref + blend * wet,
        int(sl[-1] >= 450),
        int(kk < 1.7 * k),
        int(sl[-1] - sl[0] >= 150),
        sum(a for a, b in zip(dz, sl) if b >= 450) / z,
    ]
    assert len(shape) == len(shapenames), (len(shape), len(shapenames))
    return t + extra + shape


def matrix(xx):
    a = np.array([row(x) for x in xx], float)
    assert np.all(np.isfinite(a) | np.isnan(a)) and np.all(
        (a[:, 19] > 0) & (a[:, 19] <= a[:, 0] * 0.5 + 1.0e-7)
    )
    return a


names = oldnames + features + shapenames


def calc(a):
    col = lambda n: a[:, names.index(n)]
    return NS(
        d=a[:, 0],
        z=a[:, 19],
        p=a[:, 20],
        gap=G * (a[:, 0] - a[:, 19]),
        local=a[:, 24],
        gas=col("gas_effective"),
        wet=col("wet_effective"),
        rate=col("long_rate"),
        size=col("scaled_gap"),
        last=col("last_den"),
        trend=col("slope_fit"),
    )


def physical(b, rho):
    return b.p + b.gap * np.clip(rho, 0, 1500)


def response(a, y):
    return (y - a.p) / a.gap


def weight(fam):
    c = Counter(fam)
    w = np.array([1 / c[k] for k in fam])
    return w / w.mean()
