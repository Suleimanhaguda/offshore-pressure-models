"""Check the field split and rebuild Gulf pressure inputs from Supplement 3.

Station depths in this file already account for well geometry. The source
table supplies repeated pressures at each fixed depth. No fitting is done.
"""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from reproduce import records, points, keys, ordered, require, check_split

METRES_PER_FOOT = 0.3048
MPA_PER_PSI = 0.006894757293168


def field_fold(group):
    """Recreate the fixed field assignment used in the original study, numbered 0 to 4."""
    label = ("paper2-shut-in-v1|" + str(group)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(label).digest(), "big") % 5


def profile(rows, training):
    """Combine repeats and keep the first half, later stations and target separate."""
    md = [r[0] for r in rows]
    z = np.asarray([r[1] for r in rows], float)
    require(
        z[0] == 0 and z[-1] >= 1000 - 1e-7 and np.all(np.diff(z) > 0),
        "Check vertical depths",
    )
    require(
        np.all(np.diff(md) > 0) and all(min(r[2]) > 0 for r in rows),
        "Check station order and pressure",
    )
    for values in (rows[0][2], rows[-1][2]):
        require(
            9 * max(values) <= 11 * min(values) + 1e-7,
            "Inconsistent repeated endpoint pressure",
        )
    p = [statistics.median(r[2]) for r in rows]
    depth = float(z[-1])
    upper = [i for i, v in enumerate(z) if 0 < v <= depth / 2 + 1e-8]
    require(bool(upper), "No subsurface point in the first half")
    early = dict(
        surface=p[0] * MPA_PER_PSI,
        depth=depth * METRES_PER_FOOT,
        md=md[-1] * METRES_PER_FOOT,
        steps=[[z[i], p[i]] for i in upper],
    )
    extra = [[md[i], len(rows[i][2]), min(rows[i][2]), max(rows[i][2])] for i in upper]
    options = [i for i, t in enumerate(z) if 0.65 - 1e-9 <= t / depth <= 0.85 + 1e-9]

    def pair(i):
        return (
            [float(z[i]) * METRES_PER_FOOT, p[i] * MPA_PER_PSI]
            if i is not None
            else [0.0, 0.0]
        )

    def distance(i):
        gap = abs(z[i] - 0.75 * depth)
        return (gap if training else round(gap * METRES_PER_FOOT, 8), z[i])

    mid = min(options, key=distance, default=None)
    next_points = dict(
        count=len(options),
        normal=pair(mid),
        shallower=pair(min(options, default=None)),
        deeper=pair(max(options, default=None)),
    )
    return early, extra, next_points, p[-1] * MPA_PER_PSI


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-7, rtol=0)


def rebuild(root, out=None):
    train, test = points(root, "gulf_train"), points(root, "gulf_test")
    check_split(root, train, test)
    ids = keys(train + test)
    meta = ordered(records(root, "assignment"), ids)
    n = len(train)
    scale = records(root, "cutoff")
    for r in scale:
        require(field_fold(r["cluster"]) == int(r["fold"]), "Check calibration fold")
    target = ordered(records(root, "gulf_target"), keys(test))
    scheduled = ordered(points(root, "gulf_later"), keys(test))
    stations = ordered(points(root, "stations"), ids)
    rebuilt, remaining, truth = [], [], []
    for i, (station, tag, prepared) in enumerate(zip(stations, meta, train + test)):
        train_point = i < n
        early, extra, next_points, y = profile(station["rows"], train_point)
        for k, val in early.items():
            close(val, prepared["x"][k])
        close(extra, prepared["extra"])
        # Preserve archived precision for prediction. Even small changes near
        # a tree boundary can move a point between adjacent leaves.
        item = dict(
            survey=tag["survey"],
            family=tag["family"],
            x=prepared["x"],
            extra=prepared["extra"],
        )
        if train_point:
            fold = field_fold(tag["cluster"])
            require(
                fold + 1 == int(tag["fold"]) and fold == prepared["fold"],
                "Training fold mismatch",
            )
            close(next_points["normal"], prepared["stop"])
            close(y, prepared["y"])
            item.update(
                original_family=tag["family"],
                field=tag["field"],
                cluster=tag["cluster"],
                fold=fold,
                y=prepared["y"],
                stop=prepared["stop"],
            )
        else:
            for k, val in next_points.items():
                close(val, scheduled[i - n][k])
            close(y, float(target[i - n]["pressure_MPa"]))
            remaining.append(dict(survey=tag["survey"], **next_points))
            truth.append((tag["survey"], y))
        rebuilt.append(item)
    if out:
        require(
            not out.exists() and root.resolve() not in out.resolve().parents,
            "Choose a new output directory outside the inputs folder",
        )
        out.mkdir(parents=True)
        for name, block in [
            ("gulf_train", rebuilt[:n]),
            ("gulf_test", rebuilt[n:]),
            ("gulf_later", remaining),
        ]:
            (out / (name + ".json")).write_text(
                json.dumps(block, allow_nan=False) + "\n", encoding="utf-8"
            )
        with (out / "gulf_target.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["survey", "pressure_MPa"])
            writer.writerows(truth)
    print("Verified", len(ids), "Gulf points and all five training folds.")
    print("Depth comparisons:", sum(v["count"] >= 2 for v in remaining))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=Path("inputs"))
    p.add_argument(
        "--out", type=Path, help="Optional new directory for checked Gulf files"
    )
    a = p.parse_args()
    rebuild(a.inputs, a.out)
