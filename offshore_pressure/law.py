"""Hydrostatic pressure and local density for the shared pressure inputs."""

import numpy as np

G = 9.80665e-6

names = "target_m observed_m remaining_m fraction upper_count surface_MPa current_MPa local_density whole_density previous_density change relative_change gas_reference excess ratio fraction_added pressure_scale line_MPa surface_ratio projected_change observed_disagreement last_step liquid net_drop".split()


def point(d, s, upper, extra=None):
    """Depths in metres, pressure in MPa. Supply an ordered list of positive upper depths and measured pressures."""
    pts = [(0.0, s)] + [tuple(p) for p in upper]
    assert (
        len(pts) >= 2
        and d > 0
        and s > 0
        and all(a < z <= 0.5 * d + 1.0e-7 and p > 0 for (a, _), (z, p) in zip(pts, pts[1:]))
    )
    z, p = pts[-1]
    a, v = next(
        (a, v) for a, v in reversed(pts) if a <= z - min(z, max(100.0, 0.25 * z)) + 1.0e-7
    )
    rho = (p - v) / (G * (z - a))
    prev = (p - s) / (G * z)
    step = z - a
    residual = abs(rho - prev) * G * step
    if extra is not None:
        a, v = z, p
        z, p = extra
        assert 0.65 - 1.0e-7 <= z / d <= 0.85 + 1.0e-7 and p > 0
        prev = rho
        step = z - a
        rho = (p - v) / (G * step)
        residual = abs(p - v - G * step * np.clip(prev, 0, 1500))
    h = d - z
    g = G * h
    gas = p * np.expm1(9.80665 * 0.020 / (8.314462618 * 330 * 0.9) * h) / g
    line = p + g * np.clip(rho, 0, 1500)
    x = np.array(
        [
            d,
            z,
            h,
            z / d,
            len(upper),
            s,
            p,
            rho,
            (p - s) / (G * z),
            prev,
            rho - prev,
            abs(rho - prev) / (abs(prev) + 50),
            gas,
            rho - gas,
            rho / (gas + 5),
            (line - p) / line,
            p / g,
            line,
            s / p,
            abs(rho - prev) * g,
            residual,
            step,
            float(rho >= 450),
            (s - p) / d,
        ]
    )
    assert len(x) == len(names) and np.isfinite(x).all()
    return x
