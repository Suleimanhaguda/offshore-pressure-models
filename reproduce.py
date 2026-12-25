"""Repeat the manuscript comparisons from the prepared points in Supplement 3.

Run python reproduce.py --help. The input directory is read-only.
Measured test pressures are read only after the predictions and selections.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from offshore_pressure import repeat, study
from offshore_pressure.columns import HISTORY
from offshore_pressure.physics import weight as family_weights


def records(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def points(root, name):
    return json.loads((root / (name + ".json")).read_text(encoding="utf-8"))


def keys(rows):
    ids = [r["survey"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated test identifier")
    return ids


def ordered(rows, ids):
    lookup = dict(zip(keys(rows), rows))
    if set(lookup) != set(ids):
        raise ValueError("Test identifiers do not match")
    return [lookup[i] for i in ids]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(out, name, **cols):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(cols.keys())
        for r in zip(*cols.values(), strict=True):
            w.writerow(["" if isinstance(t, float) and np.isnan(t) else t for t in r])


def measured(root, name, ids):
    rows = ordered(records(root, name + "_target"), ids)
    y = np.array([float(r["pressure_MPa"]) for r in rows])
    require(np.all(np.isfinite(y) & (y > 0)), "Invalid measured pressure")
    return y


def check_split(root, train, test):
    # Use archived assignments. A new random split changes the study.
    ids = keys(train + test)
    assignment = ordered(records(root, "assignment"), ids)
    dev, held = assignment[: len(train)], assignment[len(train) :]
    require((len(dev), len(held)) == (843, 1701), "Unexpected size of Gulf data")
    for subset, rows, group in (("train", train, dev), ("test", test, held)):
        for row, tag in zip(rows, group):
            require(
                tag["subset"] == subset and tag["family"] == row["family"],
                "Wrong family or split",
            )
            if subset == "train":
                require(
                    int(tag["fold"]) == row["fold"] + 1
                    and tag["field"] == row["field"]
                    and tag["cluster"] == row["cluster"],
                    "Wrong training group",
                )
    for key, counts in (("family", (662, 1693)), ("cluster", (208, 389))):
        require(
            tuple(len({t[key] for t in subset}) for subset in (dev, held)) == counts,
            key,
        )
    for key in ("family", "field", "cluster"):
        groups = {}
        for row in dev:
            require(
                groups.setdefault(row[key], row["fold"]) == row["fold"],
                "Split field or family",
            )
    counts = Counter(r["fold"] for r in train)
    require(
        [counts[i] for i in range(5)] == [223, 206, 152, 138, 124], "Check field groups"
    )
    calibration = records(root, "cutoff")
    require(
        len(calibration) == 3623 and set(keys(train)) <= set(keys(calibration)),
        "Cutoff points",
    )
    require(
        not {t["family"] for t in calibration} & {t["family"] for t in held},
        "Shared family",
    )
    seen = {r["cluster"] for r in calibration}
    independent = np.array([r["cluster"] not in seen for r in held])
    require(
        independent.sum() == 1079 and len({t["cluster"] for t in held} - seen) == 214,
        "Unexpected number of independent wells or field groups",
    )
    # Recheck the cutoff using stored out-of-group scores, never the 1,701 test outcomes.
    for j in range(800, 976, 25):
        sub = [t for t in calibration if float(t["score"]) >= j / 1000]
        if len(sub) < 100 or len({t["cluster"] for t in sub}) < 20:
            continue
        hits = sum(
            abs(float(t["reference"]) - float(t["measured"]))
            <= 0.1 * float(t["measured"])
            for t in sub
        )
        if hits / len(sub) >= 0.94:
            require(j == 825, "Cutoff mismatch")
            break
    else:
        raise ValueError("No cutoff qualified")
    return held, independent


def select(ids, tags, first, eligible):
    source = np.array([r["source"] for r in tags])
    plans = {}
    for rule in ("expected_gain", "reliability"):
        pick = np.zeros(len(ids), dtype=bool)
        for s, total, count in (
            ("path", 1355, 469),
            ("reported", 206, 98),
            ("shared", 33, 6),
        ):
            ix = np.flatnonzero(eligible & (source == s))
            require(len(ix) == total, "Check depth source")
            rank = study.rank_wells(
                [ids[i] for i in ix], {rule: first[rule][ix]}, count, rule
            )
            pick[ix[rank]] = True
        plans[rule] = pick
    require(
        np.array_equal(plans["reliability"], (first["reliability"] < 0.825) & eligible),
        "Check model version, training order and reliability scores",
    )
    return plans


def matched(train, test, history, score):
    """Change only the response. Keep inputs, weights, reporting rule and route fixed."""
    hist = repeat.history

    def basic(z):
        return dict(x=repeat.transfer.vars_for(z, "full"), p=z["pv"], a=z["gh"])

    z, v = repeat.encode(train), repeat.encode(test)
    views = [basic(q) for q in (z, repeat.encode(train, 0), repeat.encode(train, -1))]
    small = {k: np.concatenate([f[k] for f in views]) for k in views[0]}
    rich = hist.convert(z, history)
    current = hist.convert(v, history)
    weight = family_weights(np.array([r["original_family"] for r in train]))
    y = np.array([r["y"] for r in train])

    def fit(a, b, target, w, seed, direct):
        rho = np.clip((target - a["p"]) / a["a"], 0, 1500)
        value = a["p"] + a["a"] * rho if direct else rho
        tree = ExtraTreesRegressor(
            n_estimators=240,
            max_features=0.65,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=1,
        ).fit(a["x"], value, sample_weight=w)
        state = tree, tree.apply(a["x"]), value, w
        if direct:
            # Map pressure in each leaf to density at the test well for the common reporting rule.
            q = -b["p"] / b["a"]
            return hist.hist(state, dict(b, gas=q, liquid=q + 1 / b["a"]), "fluid")
        return hist.hist(state, b, "density")

    out = {}
    for direct, label in [
        (True, "same_inputs_pressure"),
        (False, "same_inputs_density"),
    ]:
        p = fit(
            small,
            basic(v),
            np.tile(y, 3),
            np.hstack((0.5 * weight, 0.25 * weight, 0.25 * weight)),
            161216,
            direct,
        )
        q = fit(
            rich,
            current,
            y,
            hist.weight([dict(api=r["family"]) for r in train]),
            21216,
            direct,
        )
        out[label] = hist.curves(current, np.where((score < 0.825)[:, None], q, p))[
            "max0.02"
        ]
    return out


def summary(y, p):
    error = np.abs(y - p)
    sst = np.square(y - y.mean()).sum()
    return [
        len(y),
        error.mean(),
        100 * np.mean(error / y),
        1 - np.square(error).sum() / sst if sst else np.nan,
        100 * np.mean(error <= 0.10 * y + 1e-11),
    ]


def gulf(root, out, scores):
    train, test = points(root, "gulf_train"), points(root, "gulf_test")
    ids = keys(test)
    tags, independent = check_split(root, train, test)
    history = {
        r["survey"]: {k: float(r[k]) for k in HISTORY} for r in records(root, "history")
    }
    print("Training Gulf models and well selection rule ...", flush=True)
    fitted = study.train_gulf(train, history)
    selector = study.train_selection(train, history)
    first = study.predict_gulf(fitted, test, history, selector)
    first.update(matched(train, test, history, first["reliability"]))
    print("Estimating pressure at the available gauge depths ...", flush=True)
    later = ordered(points(root, "gulf_later"), ids)
    eligible = np.array([t["count"] > 0 for t in later])
    pairs = np.array([t["count"] >= 2 for t in later])
    require((eligible.sum(), pairs.sum()) == (1594, 678), "Check available depths")
    plans = select(ids, tags, first, eligible)

    def update(name, mask):
        indexes = np.flatnonzero(mask)
        return study.update_gulf(
            fitted,
            [test[i] for i in indexes],
            history,
            [later[i][name] for i in indexes],
        )

    added = update("normal", eligible)
    full = {}
    for k, values in added.items():
        arr = np.full(len(ids), np.nan)
        arr[eligible] = values
        full[k] = arr
    depth = {k: update(k, pairs) for k in ("shallower", "deeper")}
    depth["normal"] = {k: v[pairs] for k, v in full.items()}
    y = measured(root, "gulf", ids)

    def record(area, label, p, mask):
        scores.append([area, label, *summary(y[mask], p[mask])])

    for k, p in first.items():
        if k in ("expected_gain", "reliability"):
            continue
        record("Gulf", k, p, slice(None))
        record("Gulf, fields outside development", k, p, independent)
    results = {}
    for rule, pick in plans.items():
        for method in ("maximum_agreement", "adjusted_agreement", "weighted_median"):
            label = rule + "_" + method
            p = np.where(pick, full[method], first["model1"])
            record("Gulf", label, p, slice(None))
            results[label] = p
    for k, p in added.items():
        scores.append(["Gulf, additional measurement", k, *summary(y[eligible], p)])
    save(
        out,
        "gulf",
        survey=ids,
        measured=y,
        independent=independent.astype(int),
        **first,
        selected_gain=plans["expected_gain"].astype(int),
        selected_low=plans["reliability"].astype(int),
        **{"added_" + k: v for k, v in full.items()},
        **results,
    )
    dest = np.array([t["x"]["depth"] for t in test])[pairs]
    za, pa = np.array([v["normal"] for v in later])[pairs].T
    zb, pb = np.array([v["deeper"] for v in later])[pairs].T
    a, b = [depth[k]["weighted_median"] for k in ("normal", "deeper")]
    effects = study.depth_effect(y[pairs], a, b, pa, pb, dest - za, dest - zb)
    depthcols = {}
    for name, est in depth.items():
        for k in ("weighted_median", "local_gradient"):
            scores.append(["Depth comparison, " + name, k, *summary(y[pairs], est[k])])
            depthcols[name + "_" + k] = est[k]
    save(
        out,
        "depth",
        survey=np.array(ids)[pairs],
        measured=y[pairs],
        depth_A=za,
        depth_B=zb,
        **depthcols,
        **effects,
    )
    print(
        "Wells selected by both rules:",
        sum(plans["reliability"] & plans["expected_gain"]),
    )
    print(
        "Different positions:",
        sum(za != zb),
        " Mean change in error (MPa):",
        effects["total"].mean(),
    )
    return fitted, history


def other(root, out, scores, fitted, history):
    rows = points(root, "north_test")
    ids = keys(rows)
    first = study.predict_gulf(fitted, rows, history)
    stops = ordered(points(root, "north_later"), ids)
    later = study.update_gulf(fitted, rows, history, [r["stop"] for r in stops])
    y = measured(root, "north", ids)
    save(
        out,
        "north",
        survey=ids,
        measured=y,
        initial=first["model1"],
        initial_gradient=first["local_gradient"],
        updated=later["maximum_agreement"],
        updated_gradient=later["local_gradient"],
    )
    print("Training the separate regional model ...", flush=True)
    train = points(root, "region_train")
    rows = points(root, "region_test")
    ids = keys(rows)
    require(
        len(train) == 2457 and len(ids) == 445 and not set(ids) & set(keys(train)),
        "Regional split",
    )
    model = study.train_regional(train)
    first = study.predict_regional(model, rows)
    later = ordered(points(root, "region_later"), ids)
    updated = study.update_regional(model, rows, [r["point"] for r in later])
    y = measured(root, "region", ids)
    area = np.array([r["area"] for r in ordered(records(root, "region_target"), ids)])
    for name in ("verified", "assumed", "SA", "UT", "NWT"):
        ix = area == name
        for label, values in [("initial", first), ("updated", updated)]:
            for key, v in values.items():
                scores.append([name, label + "_" + key, *summary(y[ix], v[ix])])
    save(
        out,
        "region",
        survey=ids,
        area=area,
        measured=y,
        initial=first["model5"],
        initial_gradient=first["local_gradient"],
        updated=updated["model5"],
        updated_gradient=updated["local_gradient"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        default=Path("inputs"),
        help="Prepared input directory from Supplement 3",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs"),
        help="New directory to receive tables",
    )
    args = parser.parse_args()
    if not (args.inputs / "assignment.csv").is_file():
        parser.error(
            "Extract Supplement 3 and specify its inputs folder with --inputs."
        )
    if args.out.exists() or args.inputs.resolve() in args.out.resolve().parents:
        parser.error("Choose a new output directory outside the inputs folder.")
    args.out.mkdir(parents=True)
    scores = []
    fitted, history = gulf(args.inputs, args.out, scores)
    other(args.inputs, args.out, scores, fitted, history)
    with (args.out / "accuracy.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "group",
                "estimate",
                "points",
                "MAE_MPa",
                "MAPE_percent",
                "R_squared",
                "within_10_percent",
            ]
        )
        writer.writerows(scores)
    print("Saved results in", args.out)


if __name__ == "__main__":
    main()
