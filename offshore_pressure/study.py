"""Train and use the five pressure models on prepared records.

Pressure is in MPa and vertical depth in m at the input and output of
the regional model. The four Gulf models preserve the field units in
the original data. See README.md for the full input definitions.
"""

from collections import Counter

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from . import offshore, repeat, value_model
from .base import G
from .columns import HISTORY


def _history(rows, history):
    """Order the inputs explicitly so column order does not depend on the reader."""
    out = {}
    for row in rows:
        key = row["survey"]
        if key in out:
            raise ValueError("Each test needs its own survey key")
        out[key] = {k: float(history[key][k]) for k in HISTORY}
        if not np.isfinite(list(out[key].values())).all():
            raise ValueError("Check history for missing values")
    return out


def _controls(rows, added):
    selected = [r for r in rows if not added or r["stop"][0] > 0]
    x = np.stack(
        [offshore.features(value_model.data(r), r["stop"] if added else None) for r in selected]
    )
    assert x.shape[1] == 59
    p = x[:, 6]
    y = np.asarray([r["y"] for r in selected])
    density = offshore.bound((y - p) / (G * x[:, 2]))
    rise = density * G * x[:, 2]
    count = Counter(r["family"] for r in selected)
    weight = np.array([1 / count[r["family"]] for r in selected])

    def fit(target):
        model = ExtraTreesRegressor(
            n_estimators=240,
            max_features=0.65,
            min_samples_leaf=5,
            max_depth=16,
            random_state=1052,
            n_jobs=1,
        )
        return model.fit(x, target, sample_weight=weight)

    return [fit(response) for response in (density, rise, p + rise)]


def _predict_controls(forest, x):
    p = x[:, 6]
    density, rise, pressure = [model.predict(x) for model in forest]
    return dict(
        model2=offshore.pressure(x, density),
        model3=np.clip(p + rise, p, p + G * 1500 * x[:, 2]),
        model4=np.clip(pressure, p, p + G * 1500 * x[:, 2]),
        local_gradient=x[:, 17],
    )


def train_gulf(rows, history):
    """Fit Models 1 to 4. Keep each field group and well family in a single fold."""
    if len(set(r["fold"] for r in rows)) < 2:
        raise ValueError("At least two training folds are required")
    if not any(r["stop"][0] > 0 for r in rows):
        raise ValueError("Training requires measurements between 65% and 85% of target depth")
    past = _history(rows, history)
    return dict(
        physics=value_model.foldfit(rows, past),
        controls=_controls(rows, False),
        updated_controls=_controls(rows, True),
        families={r["family"] for r in rows},
    )


def train_selection(rows, history):
    """Fit the well ranking rule using pressure predictions for held-out field groups."""
    past = _history(rows, history)
    groups = sorted(set(r["fold"] for r in rows))
    if len(groups) < 3:
        raise ValueError("Use three or more training folds with disjoint field groups")
    inputs, errors, families = [], [], []
    for j in groups:
        train = [r for r in rows if r["fold"] != j]
        test = [r for r in rows if r["fold"] == j]
        for key in ("field", "family", "cluster", "survey"):
            assert not {r[key] for r in train} & {r[key] for r in test}
        fitted = value_model.foldfit(train, past)
        z = repeat.encode(test)
        initial = repeat.half(fitted, z, past)
        later = repeat.after(fitted, z, past, np.array([t["stop"] for t in test]), initial)
        for i, row in enumerate(test):
            if not later["available"][i]:
                continue
            p0 = initial["half"][i]
            p1 = later["extra"][i]
            inputs.append(value_model.features(value_model.data(row), p0, initial["score"][i]))
            errors.append(abs(row["y"] - p0) - abs(row["y"] - p1))
            families.append(row["family"])
    assert np.shape(inputs)[1] == 17
    counts = Counter(families)
    return value_model.fit(inputs, errors, [1.0 / counts[key] for key in families])


def _validate_inputs(fit, rows):
    if any("y" in r or "stop" in r or "actual" in r for r in rows):
        raise ValueError("Keep test targets and later pressures separate")
    if fit["families"] & {r["family"] for r in rows}:
        raise ValueError("A test well family is also in the training data")


def predict_gulf(fit, rows, history, selector=None):
    """Return well estimates and reliability before using any later measurement."""
    _validate_inputs(fit, rows)
    past = _history(rows, history)
    z = repeat.encode(rows)
    first = repeat.half(fit["physics"], z, past)
    x = np.stack([offshore.features(value_model.data(t)) for t in rows])
    out = _predict_controls(fit["controls"], x)
    out.update(model1=first["half"], reliability=first["score"])
    if selector is not None:
        plan = [
            value_model.features(value_model.data(t), first["half"][i], first["score"][i])
            for i, t in enumerate(rows)
        ]
        out["expected_gain"] = selector.predict(np.stack(plan))
    return out


def update_gulf(fit, rows, history, measurements):
    """Update with one depth and pressure per well. Inputs are ordered as in rows."""
    _validate_inputs(fit, rows)
    past = _history(rows, history)
    stops = np.asarray(measurements, dtype=float)
    if stops.shape != (len(rows), 2) or not np.all(stops > 0):
        raise ValueError(
            "Supply exactly one positive (depth m, pressure MPa) pair for each well"
        )
    depth = np.asarray([r["x"]["depth"] for r in rows], float)
    if not np.isfinite(stops).all() or np.any(
        (stops[:, 0] / depth < 0.65 - 1.0e-7) | (stops[:, 0] / depth > 0.85 + 1.0e-7)
    ):
        raise ValueError("Choose a gauge depth from 65% to 85% of target depth")
    ok, new = repeat.added.more(stops, repeat.encode(rows), past)
    assert np.all(ok)
    hist = (
        sum(repeat.history.hist(fit["physics"]["add"][k], new, k) for k in ("density", "slope"))
        * 0.5
    )
    curves = repeat.history.curves(new, hist)
    x = np.stack(
        [offshore.features(value_model.data(t), list(stops[i])) for i, t in enumerate(rows)]
    )
    out = _predict_controls(fit["updated_controls"], x)
    out.update(
        maximum_agreement=curves["max0.0"],
        weighted_median=curves["median"],
        adjusted_agreement=curves["max0.02"],
    )
    return out


def rank_wells(ids, predictions, budget, rule="expected_gain"):
    """Select from eligible wells at one budget. Run separately for each depth source."""
    if rule not in ("expected_gain", "reliability"):
        raise ValueError("Unknown selection rule")
    if not 0 <= budget <= len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Check budget and well identifiers")
    value = np.asarray(predictions[rule], float)
    if value.shape != (len(ids),) or not np.isfinite(value).all():
        raise ValueError("One score per eligible well is required")
    order = np.lexsort((np.asarray(ids), -value if rule == "expected_gain" else value))
    return order[:budget]


def train_regional(rows):
    """Fit both stages of Model 5. The optional point is a pair of depth and pressure."""
    stages = {}
    for added in (False, True):
        train = [r for r in rows if not added or r["point"] is not None]
        x = np.stack([offshore.features(r, r["point"] if added else None) for r in train])
        y = np.array([r["actual"] for r in train])
        field = np.array([r["group"] for r in train])
        stages[added] = offshore.fit(x, y, field)
    return stages


def predict_regional(model, rows, measurements=None):
    """Estimate pressure using Model 5 and the local gradient."""
    if any("actual" in r or "point" in r or "y" in r for r in rows):
        raise ValueError("Leave out target pressures and pass later measurements separately")
    added = measurements is not None
    if added and len(measurements) != len(rows):
        raise ValueError("One additional pressure measurement per well is required")
    for i, row in enumerate(rows):
        target, surface = row["target"], row["surface"]
        upper = np.asarray(row["upper"], float)
        if not (np.isfinite([target, surface]).all() and min(target, surface) > 0):
            raise ValueError("Check target depth and surface pressure")
        if (
            upper.ndim != 2
            or upper.shape[1] != 2
            or len(upper) == 0
            or not np.all(np.isfinite(upper))
            or np.any(upper <= 0)
            or np.any(np.diff(upper[:, 0]) <= 0)
            or upper[-1, 0] > 0.5 * target + 1.0e-7
        ):
            raise ValueError(
                "Supply positive upper pressures at increasing depths down to 50% of target depth"
            )
        if added:
            z, pressure = measurements[i]
            if not (
                np.isfinite([z, pressure]).all()
                and pressure > 0
                and 0.65 - 1.0e-7 <= z / target <= 0.85 + 1.0e-7
            ):
                raise ValueError(
                    "Choose a positive pressure between 65% and 85% of target depth"
                )
    x = np.stack(
        [offshore.features(t, measurements[i] if added else None) for i, t in enumerate(rows)]
    )
    out = offshore.method_options(x, model[added])
    return dict(model5=out["shift" if added else "direct"], local_gradient=out["line"])


def depth_effect(measured, first, second, pressure_a, pressure_b, height_a, height_b):
    """Split the change in absolute error in both orders. Positive means improved."""
    y, pa, pb, ga, gb, ha, hb = map(
        lambda v: np.asarray(v, float),
        (measured, first, second, pressure_a, pressure_b, height_a, height_b),
    )
    if np.any(ha <= 0) or np.any(hb <= 0):
        raise ValueError("Column heights must be positive")
    start, end = abs(pa - y), abs(pb - y)
    fixed_density = abs(gb + (pa - ga) * hb / ha - y)
    fixed_position = abs(ga + (pb - gb) * ha / hb - y)
    return dict(
        total=start - end,
        position_first=start - fixed_density,
        density_second=fixed_density - end,
        density_first=start - fixed_position,
        position_second=fixed_position - end,
    )


def update_regional(model, rows, measurements):
    """Keep the earlier pressure when a well has no suitable extra measurement."""
    if len(rows) != len(measurements):
        raise ValueError("Use one pair per well, or None where the pressure was unavailable")
    out = predict_regional(model, rows)
    indices = [i for i, value in enumerate(measurements) if value is not None]
    if indices:
        later = predict_regional(
            model, [rows[i] for i in indices], [measurements[i] for i in indices]
        )
        for name in out:
            out[name][indices] = later[name]
    return out
