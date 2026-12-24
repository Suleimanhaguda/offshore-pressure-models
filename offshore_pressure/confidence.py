"""Estimate the chance that the reference pressure is within 10% of measured pressure."""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .models import HGC
from .physics import calc


def reliability_inputs(X, p, key):
    a = calc(X)
    sel = p[key]
    mix = np.vstack(
        [
            p[k]
            for k in [
                "joint_median",
                "log_slope",
                "joint_broad",
                "joint_peak",
                "smooth",
                "switch",
                "shape",
                "line",
                "gas",
                "original",
                "direct",
            ]
        ]
    )
    aux = [
        sel / (1000 * a.gap),
        (sel - a.p) / sel,
        sel / a.d,
        np.std(mix, 0) / sel,
        np.ptp(mix, axis=0) / sel,
        abs(sel - p["gas"]) / sel,
        abs(sel - p["line"]) / sel,
        abs(p["blend"] - p["switch"]) / sel,
        np.abs(p["joint_avg"] - p["joint_peak"]) / sel,
        np.min(mix, 0) / sel,
        np.max(mix, 0) / sel,
    ]
    return np.column_stack([X, *aux])


def fit_reliability(Z, hit):
    g = HGC(
        max_iter=90,
        max_leaf_nodes=6,
        min_samples_leaf=40,
        learning_rate=0.055,
        l2_regularization=1.5,
        early_stopping=False,
        random_state=51,
    )
    e = ExtraTreesClassifier(
        n_estimators=200, min_samples_leaf=12, max_features=0.7, random_state=51, n_jobs=1
    )
    return g.fit(Z, hit), e.fit(np.nan_to_num(Z, nan=-100.0), hit)


def reliability_score(model, Z):
    g, e = model
    return (
        0.5 * g.predict_proba(Z)[:, 1]
        + 0.5 * e.predict_proba(np.nan_to_num(Z, nan=-100.0))[:, 1]
    )
