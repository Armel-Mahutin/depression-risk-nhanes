"""Develop, validate and save the depression-screening model (version 2).

Design (TRIPOD+AI, type 2b: temporal validation)
- Data: NHANESraw (R package NHANES), real participants of NHANES 2009-2010 and
  2011-2012, with survey weights and design (strata, PSU). No resampled rows.
- Outcome: positive PHQ-2 screen (score >= 3). NHANESraw merges answers 2 and 3
  into "Most"; the primary analysis scores it 2 (lower bound), a sensitivity
  analysis scores it 3 (upper bound).
- Development: 2009-2010. Validation: 2011-2012, never used before the final
  evaluation. All performance measures are survey-weighted (MEC weights) and
  their 95% CIs come from a Rao-Wu bootstrap of PSUs within strata.
- Candidates: logistic regression (linear terms), logistic regression with
  spline terms, gradient boosting. Hyperparameters and the model are chosen by
  5-fold cross-validation on the development data only, with a pre-stated rule:
  keep the simplest model unless a more complex one gains >= 0.01 in AUC.
- Deployed model: the selected specification refitted on both cycles.

Usage: python train.py
"""
from __future__ import annotations

import base64
import json
from datetime import date
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

from features import CATEGORICAL, FEATURES, NUMERIC, build_dataset, load_raw

SEED = 2026
ROOT = Path(__file__).resolve().parent
TARGET_SENSITIVITY = 0.80
N_BOOT = 500
SMOOTH = ["Age", "Poverty", "BMI", "SleepHrsNight"]      # spline terms
SKEWED = ["AlcoholYear", "DaysPhysHlthBad"]               # log(1 + x), linear


# ---------------------------------------------------------------- pipelines
def _categorical():
    return Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(handle_unknown="ignore"))])


def logistic_linear(C: float) -> Pipeline:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    prep = ColumnTransformer([
        ("num", num, NUMERIC),
        ("miss", MissingIndicator(features="all"), NUMERIC),
        ("cat", _categorical(), CATEGORICAL)])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(C=C, max_iter=5000))])


def logistic_spline(C: float) -> Pipeline:
    smooth = Pipeline([("impute", SimpleImputer(strategy="median")),
                       ("spline", SplineTransformer(n_knots=4, degree=3, knots="quantile",
                                                    extrapolation="linear")),
                       ("scale", StandardScaler())])
    skewed = Pipeline([("impute", SimpleImputer(strategy="median")),
                       ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                       ("scale", StandardScaler())])
    prep = ColumnTransformer([
        ("smooth", smooth, SMOOTH),
        ("skewed", skewed, SKEWED),
        ("miss", MissingIndicator(features="all"), NUMERIC),
        ("cat", _categorical(), CATEGORICAL)])
    return Pipeline([("prep", prep), ("clf", LogisticRegression(C=C, max_iter=5000))])


def boosting(max_iter: int, leaves: int) -> Pipeline:
    prep = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", _categorical(), CATEGORICAL)])
    clf = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=max_iter, max_leaf_nodes=leaves,
                                         min_samples_leaf=40, l2_regularization=1.0,
                                         random_state=SEED)
    return Pipeline([("prep", prep), ("clf", clf)])


GRIDS = {
    "logistic_linear": [{"C": c} for c in (0.01, 0.03, 0.1, 0.3, 1.0)],
    "logistic_spline": [{"C": c} for c in (0.01, 0.03, 0.1, 0.3, 1.0)],
    "gradient_boosting": [{"max_iter": m, "leaves": l} for m in (100, 200, 400) for l in (7, 15)],
}
BUILDERS = {"logistic_linear": logistic_linear, "logistic_spline": logistic_spline,
            "gradient_boosting": boosting}
COMPLEXITY = ["logistic_linear", "logistic_spline", "gradient_boosting"]


def fit(model: Pipeline, X, y, w) -> Pipeline:
    return model.fit(X, y, clf__sample_weight=np.asarray(w) / np.mean(w))


def oof_predictions(builder, params, X, y, w, seed=SEED) -> np.ndarray:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        m = fit(builder(**params), X.iloc[tr], y.iloc[tr], w.iloc[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
    return p


# ---------------------------------------------------- weighted performance
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration(y, p, w) -> dict:
    """Calibration-in-the-large (intercept with the linear predictor as offset)
    and calibration slope, by weighted logistic recalibration."""
    lp = logit(p)
    a = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=lp, var_weights=w).fit()
    b = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial(), var_weights=w).fit()
    return {"intercept": float(a.params[0]), "slope": float(b.params[1])}


def at_threshold(y, p, w, t) -> dict:
    y, p, w = map(np.asarray, (y, p, w))
    pos = p >= t
    tp, fn = w[pos & (y == 1)].sum(), w[~pos & (y == 1)].sum()
    tn, fp = w[~pos & (y == 0)].sum(), w[pos & (y == 0)].sum()
    return {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "ppv": tp / (tp + fp) if tp + fp else np.nan, "npv": tn / (tn + fn) if tn + fn else np.nan,
            "screen_positive_rate": (tp + fp) / w.sum()}


def metrics(y, p, w, t) -> dict:
    y, p, w = map(np.asarray, (y, p, w))
    out = {"roc_auc": roc_auc_score(y, p, sample_weight=w),
           "brier": float(np.average((p - y) ** 2, weights=w)),
           "observed_over_expected": float((w * y).sum() / (w * p).sum()),
           "prevalence": float(np.average(y, weights=w))}
    out["scaled_brier"] = 1 - out["brier"] / (out["prevalence"] * (1 - out["prevalence"]))
    out.update(calibration(y, p, w))
    out.update(at_threshold(y, p, w, t))
    return out


def threshold_for_sensitivity(y, p, w, target) -> float:
    fpr, tpr, thr = roc_curve(y, p, sample_weight=w)
    return float(thr[np.argmax(tpr >= target)])


def net_benefit(y, p, w, thresholds):
    y, p, w = map(np.asarray, (y, p, w))
    W = w.sum()
    prev = (w * y).sum() / W
    nb_model, nb_all = [], []
    for t in thresholds:
        pos = p >= t
        tp = (w * (pos & (y == 1))).sum() / W
        fp = (w * (pos & (y == 0))).sum() / W
        nb_model.append(tp - fp * t / (1 - t))
        nb_all.append(prev - (1 - prev) * t / (1 - t))
    return np.array(nb_model), np.array(nb_all)


def rao_wu_weights(design: pd.DataFrame, rng) -> np.ndarray:
    """One Rao-Wu (1988) bootstrap replicate: in each stratum, draw n_h - 1 PSUs
    with replacement and rescale their weights by n_h / (n_h - 1)."""
    w = np.zeros(len(design))
    for _, s in design.groupby("SDMVSTRA"):
        psus = s["SDMVPSU"].unique()
        n_h = len(psus)
        draw = rng.choice(psus, size=n_h - 1, replace=True)
        for psu in draw:
            idx = s.index[s["SDMVPSU"] == psu]
            w[design.index.get_indexer(idx)] += s.loc[idx, "weight"].to_numpy() * n_h / (n_h - 1)
    return w


def with_ci(d: pd.DataFrame, p: np.ndarray, t: float, n_boot=N_BOOT, seed=SEED, target="target") -> dict:
    """Point estimates (survey weights) and 95% percentile CIs (Rao-Wu bootstrap)."""
    d = d.reset_index(drop=True)
    point = metrics(d[target], p, d["weight"], t)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        wb = rao_wu_weights(d, rng)
        keep = wb > 0
        if d.loc[keep, target].nunique() < 2:
            continue
        reps.append(metrics(d.loc[keep, target], p[keep], wb[keep], t))
    reps = pd.DataFrame(reps)
    return {k: {"estimate": round(float(v), 4),
                "ci95": [round(float(reps[k].quantile(0.025)), 4), round(float(reps[k].quantile(0.975)), 4)]}
            for k, v in point.items()}


def weighted_quantile(x, w, q=0.5):
    m = ~pd.isna(x)
    x, w = np.asarray(x[m], float), np.asarray(w[m], float)
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(c, q)])


# --------------------------------------------------------------------- main
def main() -> None:
    data = build_dataset(load_raw(ROOT / "nhanesraw.csv"))
    dev = data[data["SurveyYr"] == "2009_10"].reset_index(drop=True)
    val = data[data["SurveyYr"] == "2011_12"].reset_index(drop=True)
    Xd, yd, wd = dev[FEATURES], dev["target"], dev["weight"]
    Xv, yv, wv = val[FEATURES], val["target"], val["weight"]
    print(f"Development 2009-10: n={len(dev)}, weighted prevalence={np.average(yd, weights=wd):.3f}")
    print(f"Validation 2011-12: n={len(val)}, weighted prevalence={np.average(yv, weights=wv):.3f}")

    # 1. Tuning and model choice, development data only (5-fold CV, weighted).
    tuning, best_params, cv_auc, oof = {}, {}, {}, {}
    for name in COMPLEXITY:
        res = []
        for params in GRIDS[name]:
            p = oof_predictions(BUILDERS[name], params, Xd, yd, wd)
            res.append((log_loss(yd, p, sample_weight=wd), roc_auc_score(yd, p, sample_weight=wd), params, p))
        ll, auc, params, p = min(res, key=lambda r: r[0])      # tuning criterion: log loss
        best_params[name], cv_auc[name], oof[name] = params, auc, p
        tuning[name] = [{"params": r[2], "log_loss": round(r[0], 4), "roc_auc": round(r[1], 4)} for r in res]
        print(f"CV {name}: best {params}, log loss {ll:.4f}, AUC {auc:.4f}")

    selected = COMPLEXITY[0]
    for name in COMPLEXITY[1:]:
        if cv_auc[name] - cv_auc[selected] >= 0.01:
            selected = name
    print("Selected:", selected, best_params[selected])
    build = lambda: BUILDERS[selected](**best_params[selected])

    # 2. Screening threshold from development OOF predictions (80% sensitivity).
    t_dev = threshold_for_sensitivity(yd, oof[selected], wd, TARGET_SENSITIVITY)

    # 3. Temporal validation (2011-12), never touched before this point.
    model_dev = fit(build(), Xd, yd, wd)
    pv = model_dev.predict_proba(Xv)[:, 1]
    validation = with_ci(val, pv, t_dev)
    print("Validation AUC:", validation["roc_auc"], "slope:", validation["slope"])

    # Benchmarks on the same validation set.
    def simple(cols):
        num = [c for c in cols if c in NUMERIC]
        cat = [c for c in cols if c in CATEGORICAL]
        prep = ColumnTransformer([("num", Pipeline([("i", SimpleImputer(strategy="median")),
                                                    ("s", StandardScaler())]), num),
                                  ("cat", _categorical(), cat)])
        m = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=5000))])
        m = fit(m, Xd[cols], yd, wd)
        return m.predict_proba(Xv[cols])[:, 1]
    bench = {}
    for label, cols in {"age_sex": ["Age", "Gender"], "self_rated_health_only": ["HealthGen"],
                        "age_sex_health": ["Age", "Gender", "HealthGen"]}.items():
        pb = simple(cols)
        bench[label] = round(float(roc_auc_score(yv, pb, sample_weight=wv)), 4)
    # Paired bootstrap of the AUC gain of the full model over the best benchmark.
    pb_best = simple(["Age", "Gender", "HealthGen"])
    rng = np.random.default_rng(SEED)
    gains = []
    for _ in range(N_BOOT):
        wb = rao_wu_weights(val, rng); k = wb > 0
        gains.append(roc_auc_score(yv[k], pv[k], sample_weight=wb[k]) -
                     roc_auc_score(yv[k], pb_best[k], sample_weight=wb[k]))
    bench["auc_gain_over_age_sex_health"] = {
        "estimate": round(float(roc_auc_score(yv, pv, sample_weight=wv) - bench["age_sex_health"]), 4),
        "ci95": [round(float(np.quantile(gains, 0.025)), 4), round(float(np.quantile(gains, 0.975)), 4)]}

    # Sensitivity analyses.
    sens = {
        "outcome_upper_bound_most_scored_3": with_ci(val, pv, t_dev, target="target_upper")["roc_auc"],
        "unweighted_auc": round(float(roc_auc_score(yv, pv)), 4),
    }

    # Fairness audit (Race1 is not a model input), validation set.
    fairness, fairness_ci = {}, {}
    for col in ["Gender", "Race1"]:
        fairness[col], fairness_ci[col] = {}, {}
        for g, sub in val.groupby(col):
            idx = sub.index.to_numpy()
            if sub["target"].sum() < 20:
                continue
            r = with_ci(sub, pv[idx], t_dev, n_boot=300)
            fairness[col][str(g)] = {"n": int(len(sub)), "cases": int(sub["target"].sum()),
                                     **{k: round(r[k]["estimate"], 3) for k in
                                        ("prevalence", "roc_auc", "observed_over_expected",
                                         "sensitivity", "specificity")}}
            fairness_ci[col][str(g)] = {k: r[k]["ci95"] for k in ("roc_auc", "observed_over_expected",
                                                                 "sensitivity")}

    # Global importance (validation set, weighted AUC drop).
    imp = permutation_importance(model_dev, Xv, yv, scoring="roc_auc", n_repeats=20,
                                 random_state=SEED, sample_weight=wv)
    importance = sorted(({"feature": f, "importance": round(float(m), 4)}
                         for f, m in zip(FEATURES, imp.importances_mean)), key=lambda d: -d["importance"])

    # 4. Deployed model: same specification refitted on both cycles; threshold
    #    from pooled out-of-fold predictions.
    X, y, w = data[FEATURES], data["target"], data["weight"]
    final = fit(build(), X, y, w)
    oof_all = oof_predictions(BUILDERS[selected], best_params[selected], X, y, w)
    t_final = threshold_for_sensitivity(y, oof_all, w, TARGET_SENSITIVITY)
    reference = {c: weighted_quantile(X[c], w) for c in NUMERIC}
    for c in CATEGORICAL:
        reference[c] = str(pd.Series(w.values, index=X[c].values).groupby(level=0).sum().idxmax())

    joblib.dump(final, ROOT / "model.joblib")
    (ROOT / "model.b64").write_text(base64.b64encode((ROOT / "model.joblib").read_bytes()).decode())

    est = lambda k: round(validation[k]["estimate"], 3)
    meta = {
        "model": f"{selected} {best_params[selected]}",
        "version": "2.0.0",
        "trained_on": str(date.today()),
        "data": (f"NHANES 2009-2012 (NHANESraw, real participants, survey-weighted): "
                 f"{len(data)} adults; development 2009-10 n={len(dev)}, temporal validation 2011-12 n={len(val)}"),
        "target": "Positive PHQ-2 depression screen (score >= 3) over the past 2 weeks",
        "prevalence": round(float(np.average(y, weights=w)), 3),
        "threshold": round(t_final, 4),
        "threshold_development": round(t_dev, 4),
        "cv_development": {k: round(v, 4) for k, v in cv_auc.items()},
        "tuning": tuning,
        "test": {k: est(k) for k in ("roc_auc", "brier", "scaled_brier", "observed_over_expected",
                                     "intercept", "slope", "sensitivity", "specificity", "ppv", "npv",
                                     "screen_positive_rate")},
        "validation": validation,
        "benchmarks_validation_auc": bench,
        "sensitivity_analyses": sens,
        "fairness": fairness,
        "fairness_ci95": fairness_ci,
        "importance": importance,
        "reference": reference,
    }
    (ROOT / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # Figures: ROC, calibration (weighted deciles) and decision curve, validation set.
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    fpr, tpr, _ = roc_curve(yv, pv, sample_weight=wv)
    ax[0].plot(fpr, tpr, color="#1f5f6b", lw=2,
               label=f"AUC {est('roc_auc'):.2f} ({validation['roc_auc']['ci95'][0]:.2f}-{validation['roc_auc']['ci95'][1]:.2f})")
    ax[0].plot([0, 1], [0, 1], ls="--", color="#999")
    ax[0].set(xlabel="1 - specificity", ylabel="Sensitivity", title="Discrimination (2011-12)")
    ax[0].legend(loc="lower right", frameon=False)
    dfc = pd.DataFrame({"y": yv, "p": pv, "w": wv})
    dfc["bin"] = pd.qcut(dfc["p"], 10, labels=False, duplicates="drop")
    g = dfc.groupby("bin").apply(lambda s: pd.Series({"p": np.average(s.p, weights=s.w),
                                                       "o": np.average(s.y, weights=s.w)}),
                                 include_groups=False)
    lim = max(g.max().max(), 0.05) * 1.1
    ax[1].plot(g["p"], g["o"], "o-", color="#c8964f", lw=2,
               label=f"slope {est('slope'):.2f}, O/E {est('observed_over_expected'):.2f}")
    ax[1].plot([0, lim], [0, lim], ls="--", color="#999")
    ax[1].set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted risk", ylabel="Observed proportion",
              title="Calibration (2011-12, weighted deciles)")
    ax[1].legend(loc="upper left", frameon=False)
    ths = np.linspace(0.01, 0.30, 59)
    nb_m, nb_a = net_benefit(yv, pv, wv, ths)
    ax[2].plot(ths, nb_m, color="#1f5f6b", lw=2, label="Model")
    ax[2].plot(ths, nb_a, color="#c8964f", lw=1.5, label="Screen everyone")
    ax[2].axhline(0, color="#999", ls="--", label="Screen no one")
    ax[2].set(ylim=(-0.02, max(nb_a.max(), nb_m.max()) * 1.15), xlabel="Threshold probability",
              ylabel="Net benefit", title="Decision curve (2011-12)")
    ax[2].legend(frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "performance.png", dpi=150)

    top = importance[:10][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh([d["feature"] for d in top], [d["importance"] for d in top], color="#1f5f6b")
    ax.set(xlabel="Drop in weighted AUC when shuffled (2011-12)", title="Most important features")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "importance.png", dpi=150)
    print(json.dumps({k: meta[k] for k in ("model", "prevalence", "threshold", "test",
                                           "benchmarks_validation_auc", "sensitivity_analyses")}, indent=1))


if __name__ == "__main__":
    main()
