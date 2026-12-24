"""Run the study equations on simulated wells. No study records are read."""

import argparse
import os

for thread in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[thread] = "1"

import numpy as np
from offshore_pressure import study
from offshore_pressure.base import FT, PSI, G
from offshore_pressure.columns import HISTORY


def simulated(count=265):
    """Generate artificial oil and gas columns with a reproducible random seed."""
    random = np.random.default_rng(730)
    rows, past, regional = [], {}, []
    for i in range(count):
        key = f"example-{i:04}"
        field = f"field-{i % 25:02}"
        target = random.uniform(1200, 3100)
        surface = random.uniform(2, 12)
        slope = random.uniform(45, 160) if i % 2 else random.uniform(500, 860)
        base = random.uniform(60, 180) if i % 3 == 0 else random.uniform(580, 1040)
        z = target * random.uniform(0.37, 0.49)
        a = 0.75 * target
        above = [[float(h), float(surface + G * h * slope)] for h in [0.42 * z, z]]
        later = [float(a), float(above[-1][1] + (a - z) * G * (0.2 * slope + 0.8 * base))]
        actual = float(later[1] + G * (target - a) * base)
        prior = dict(
            months=6,
            days=180,
            oil=5000.0,
            gas=1800.0,
            water_prod=900.0,
            product="Gas" if i % 2 else "Oil",
        )
        steps = [[h / FT, p / PSI] for h, p in above]
        features = dict(
            depth=float(target),
            md=float(target),
            lat=0.0,
            lon=0.0,
            water=75.0,
            hours=24.0,
            surface=float(surface),
            prior=prior,
            steps=steps,
        )
        extra = [[h, 1, p, p] for h, p in steps]
        rows.append(
            dict(
                survey=key,
                family=key,
                original_family=key,
                field=field,
                cluster=field,
                fold=i % 5,
                x=features,
                extra=extra,
                y=actual,
                stop=later,
            )
        )
        past[key] = {name: -1.0 for name in HISTORY}
        regional.append(
            dict(
                group=field,
                surface=float(surface),
                target=float(target),
                upper=above,
                point=later,
                actual=actual,
            )
        )
    return rows, past, regional


def example(full=False):
    rows, history, regional = simulated()
    split = 250
    model = study.train_regional(regional[:split])
    examples = [{k: t[k] for k in ("surface", "target", "upper")} for t in regional[split:]]
    later = [t["point"] for t in regional[split:]]
    p = study.predict_regional(model, examples)
    updated = study.update_regional(model, examples, later)
    assert np.isfinite(updated["model5"]).all()
    print("Simulated wells only. All pressures are in MPa.")
    print(
        "First well, Model 5 before and after a further measurement",
        round(p["model5"][0], 3),
        round(updated["model5"][0], 3),
    )
    if full:
        train = rows[:split]
        wells = [{k: t[k] for k in ("survey", "family", "x", "extra")} for t in rows[split:]]
        models = study.train_gulf(train, history)
        selector = study.train_selection(train, history)
        first = study.predict_gulf(models, wells, history, selector)
        print("First well at the 50% depth limit")
        for label in ("model1", "model2", "model3", "model4", "local_gradient"):
            print(label, round(first[label][0], 3))
        ids = [w["survey"] for w in wells]
        selected = study.rank_wells(ids, first, 4, "expected_gain")
        alternate = study.rank_wells(ids, first, 4, "reliability")
        print("Selected by expected error reduction", [ids[k] for k in selected])
        print("Selected by low reliability", [ids[k] for k in alternate])
        followup = study.update_gulf(
            models, [wells[k] for k in selected], history, [later[k] for k in selected]
        )
        print(
            "Weighted median pressures in the first selection",
            followup["weighted_median"].round(3),
        )
        assert all(np.isfinite(output).all() for output in followup.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Fit all five models and both selection rules"
    )
    example(parser.parse_args().all)
