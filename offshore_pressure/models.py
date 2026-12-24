"""Supporting estimates for the reliability score of Model 1."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
)
from sklearn.ensemble import (
    HistGradientBoostingClassifier as HGC,
)
from sklearn.ensemble import (
    HistGradientBoostingRegressor as HGR,
)

from .physics import calc, oldnames, physical, response, weight


def tree(loss="absolute_error", leaves=15, iterations=145, seed=51, reg=0.3):
    return HGR(
        loss=loss,
        learning_rate=0.065,
        max_iter=iterations,
        max_leaf_nodes=leaves,
        min_samples_leaf=25,
        early_stopping=False,
        l2_regularization=reg,
        random_state=seed,
    )


def focus(a, y, u):
    if u == "raw":
        return np.clip(response(a, y), 0, 1500)
    if u == "ratio":
        return np.log((np.clip(response(a, y), 0, 1500) + 60) / (60 + a.gas))
    if u == "fraction":
        return (np.clip(response(a, y), 0, 1500) - a.gas) / (1025 - a.gas)
    raise ValueError(u)


def forest(method, i):
    # Each forest predicts a similar-well distribution, not just its mean.
    if method == "extra":
        return ExtraTreesRegressor(
            n_estimators=128,
            min_samples_leaf=6,
            max_features=0.6,
            random_state=230 + i,
            n_jobs=1,
        )
    return RandomForestRegressor(
        n_estimators=88,
        min_samples_leaf=6,
        max_features=0.42,
        max_samples=0.85,
        random_state=130 + i,
        n_jobs=1,
    )


def fit(A, y, fam):
    a = calc(A)
    w = weight(fam)
    rho = response(a, y)
    rclip = np.clip(rho, 0, 1500)
    assert len(y) == len(fam) == len(A) and min(y) > 0
    data = {"original": tree().fit(A[:, : len(oldnames)], rho, sample_weight=w)}
    targets = {
        "shape": rho,
        "light_resid": rho - a.gas,
        "phase": focus(a, y, "fraction"),
        "local_adjust": rho - np.clip(a.last, 0, 1500),
        "log_adjust": focus(a, y, "ratio"),
        "log_head": np.log(y / a.p),
        "direct": np.log(y),
    }
    data["reg"] = {
        key: tree(leaves=11, iterations=110).fit(A, t, sample_weight=w)
        for key, t in targets.items()
    }
    # A learned switch between a light and heavy fluid in the unobserved section.
    mix = focus(a, y, "fraction")
    isheavy = mix > 0.32
    data["switch"] = HGC(
        max_iter=105,
        max_leaf_nodes=9,
        min_samples_leaf=30,
        learning_rate=0.055,
        l2_regularization=2,
        early_stopping=False,
        random_state=47,
    ).fit(A, isheavy, sample_weight=w)
    data["experts"] = [
        tree(leaves=7, iterations=85).fit(A[t], mix[t], sample_weight=w[t])
        for t in [~isheavy, isheavy]
    ]
    # Forest proximity weights use these training labels only.
    AA = np.nan_to_num(A, nan=-100.0)
    data["forests"] = []
    for i, (method, u) in enumerate(
        [("extra", "fraction"), ("random", "ratio"), ("extra", "ratio"), ("random", "fraction")]
    ):
        model = forest(method, i).fit(AA, focus(a, y, u), sample_weight=w)
        data["forests"].append((method, u, model, model.apply(AA)))
    data["r"] = rclip
    data["mix"] = mix
    data["w"] = w
    return data


def proximity(train, test, w):
    n, t = train.shape
    m = len(test)
    offsets = np.r_[0, (train.max(0) + 1).cumsum()[:-1]]
    dim = int((train.max(0) + 1).sum())
    ntr = (train + offsets).ravel()
    nte = (test + offsets).ravel()
    ww = np.repeat(np.sqrt(w), t)
    total = np.bincount(ntr, weights=ww, minlength=dim)
    q = csr_matrix((ww / total[ntr], ntr, np.arange(n + 1) * t), shape=(n, dim))
    v = csr_matrix((np.full(m * t, 1.0 / t), nte, np.arange(m + 1) * t), shape=(m, dim))
    return (v @ q.T).toarray()


def distribution(B, data, weights):
    # Pressure rises represented on a 5 kg/m3 density grid. Integrate the probability
    # that a choice would land within 10% of the unknown bottom pressure.
    m = len(B)
    b = calc(B)
    raw = np.rint(data["r"] / 5).astype(int)
    grid = np.arange(301) * 5.0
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
    prob = 0.5 * raw_prob + 0.5 * adj_prob
    assert np.allclose(prob.sum(1), 1.0)
    med = grid[(prob.cumsum(1) >= 0.5).argmax(1)]
    out = {"median": med, "avg": prob @ grid}
    q = b.size[:, None] + grid[None, :]
    # A small smoothing step stops a single nearby measurement from dominating the result.
    for noise, name in [(3.0, "peak"), (12.0, "broad")]:
        p = gaussian_filter1d(prob, noise, axis=1, mode="reflect")
        cum = np.column_stack([np.zeros(m), np.cumsum(p, axis=1)])
        ends = [
            np.clip(np.floor((q / v - b.size[:, None]) / 5 + 0.5), 0, len(grid)).astype(int)
            for v in [0.9, 1.1]
        ]
        diff = np.take_along_axis(cum, ends[0], 1) - np.take_along_axis(cum, ends[1], 1)
        sm = gaussian_filter1d(diff, 2, axis=1, mode="nearest")
        choice = np.argmax(sm - 0.00001 * abs(grid[None, :] - med[:, None]), axis=1)
        out[name] = grid[choice]
    return out


def one_batch(data, B):
    b = calc(B)
    q = {key: m.predict(B) for key, m in data["reg"].items()}
    scale = lambda t: b.gas + (1025.0 - b.gas) * t
    out = {
        "line": b.local,
        "gas": b.gas,
        "log_slope": b.rate,
        "original": data["original"].predict(B[:, : len(oldnames)]),
        "shape": q["shape"],
        "light_resid": b.gas + q["light_resid"],
        "phase": scale(q["phase"]),
        "local_adjust": np.clip(b.last, 0, 1500) + q["local_adjust"],
        "log_adjust": (b.gas + 60) * np.exp(q["log_adjust"]) - 60,
        "log_head": np.expm1(q["log_head"]) * b.size,
        "direct": response(b, np.exp(q["direct"])),
    }
    heavy = data["switch"].predict_proba(B)[:, 1]
    light, wet = [scale(m.predict(B)) for m in data["experts"]]
    out["switch"] = np.where(heavy > 0.5, wet, light)
    out["blend"] = light * (1 - heavy) + wet * heavy
    out["soft_switch"] = light + expit((heavy - 0.5) * 19) * (wet - light)
    out["smooth"] = np.median(
        [
            out[n]
            for n in [
                "shape",
                "phase",
                "light_resid",
                "log_head",
                "log_adjust",
                "local_adjust",
                "original",
            ]
        ],
        0,
    )
    BB = np.nan_to_num(B, nan=-100.0)
    weights = {}
    for method, u, model, tr in data["forests"]:
        weights[method] = weights.get(method, 0) + 0.5 * proximity(
            tr, model.apply(BB), data["w"]
        )
    comb = 0.5 * (weights["extra"] + weights["random"])
    for prefix, w in [
        ("extra", weights["extra"]),
        ("random", weights["random"]),
        ("joint", comb),
    ]:
        for key, v in distribution(B, data, w).items():
            out[prefix + "_" + key] = v
    out["pressure_mix"] = (
        0.5 * out["joint_broad"] + 0.25 * out["joint_peak"] + 0.25 * out["smooth"]
    )
    out["light_mix"] = (
        0.6 * out["joint_peak"] + 0.25 * out["soft_switch"] + 0.15 * out["smooth"]
    )
    out["median_mix"] = 0.5 * out["smooth"] + 0.5 * out["joint_median"]
    final = {key: physical(b, u) for key, u in out.items()}
    if "state" in data:
        from .refine import refined

        final.update(refined(B, data, comb))
    return final


def predict(data, X, batch=256):
    pieces = [one_batch(data, X[i : i + batch]) for i in range(0, len(X), batch)]
    return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
