"""Train and evaluate the depression-risk model, then save it for the API and the app.

Usage: python train.py
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from deprisk.features import CATEGORICAL, FEATURES, NUMERIC, build_dataset, load_raw

SEED = 2026
ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "model"
REPORT_DIR = ROOT / "reports"
TARGET_SENSITIVITY = 0.80


def preprocessor(scale: bool) -> ColumnTransformer:
    num = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num.append(("scale", StandardScaler()))
    cat = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
    return ColumnTransformer([("num", Pipeline(num), NUMERIC), ("cat", Pipeline(cat), CATEGORICAL)])


def candidates() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [("prep", preprocessor(scale=True)), ("clf", LogisticRegression(max_iter=2000, C=0.5))]
        ),
        "gradient_boosting": Pipeline(
            [
                ("prep", preprocessor(scale=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                        min_samples_leaf=40, l2_regularization=1.0, random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def scores(y, p) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 3),
        "pr_auc": round(float(average_precision_score(y, p)), 3),
        "brier": round(float(brier_score_loss(y, p)), 3),
    }


def threshold_for_sensitivity(y, p, target: float) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    idx = np.argmax(tpr >= target)
    return float(thr[idx])


def at_threshold(y, p, t) -> dict:
    pred = p >= t
    y = np.asarray(y)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {
        "sensitivity": round(tp / max(tp + fn, 1), 3),
        "specificity": round(tn / max(tn + fp, 1), 3),
        "ppv": round(tp / max(tp + fp, 1), 3),
        "npv": round(tn / max(tn + fn, 1), 3),
    }


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    data = build_dataset(load_raw(ROOT / "data" / "nhanes.csv"))
    X, y, groups = data[FEATURES], data["target"], data["ID"]

    # NHANES rows are resampled, so one person can appear several times:
    # all splits are grouped by participant ID to avoid leakage.
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(outer.split(X, y, groups))
    Xtr, Xte = X.iloc[train_idx], X.iloc[test_idx]
    ytr, yte = y.iloc[train_idx], y.iloc[test_idx]
    gtr = groups.iloc[train_idx]

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results, oof = {}, {}
    for name, model in candidates().items():
        p = cross_val_predict(model, Xtr, ytr, groups=gtr, cv=cv, method="predict_proba")[:, 1]
        oof[name] = p
        cv_results[name] = scores(ytr, p)
        print(f"CV {name}: {cv_results[name]}")

    # Prefer the interpretable model unless boosting is clearly better.
    lr_auc = cv_results["logistic_regression"]["roc_auc"]
    gb_auc = cv_results["gradient_boosting"]["roc_auc"]
    best = "gradient_boosting" if gb_auc - lr_auc >= 0.01 else "logistic_regression"
    print("Selected:", best)

    threshold = threshold_for_sensitivity(ytr, oof[best], TARGET_SENSITIVITY)
    model = candidates()[best].fit(Xtr, ytr)
    pte = model.predict_proba(Xte)[:, 1]
    test = {**scores(yte, pte), **at_threshold(yte, pte, threshold)}
    print("Test:", test)

    # Fairness audit on the held-out set (Race1 is not a model input).
    te = data.iloc[test_idx].assign(p=pte)
    fairness = {}
    for col in ["Gender", "Race1"]:
        fairness[col] = {}
        for g, sub in te.groupby(col):
            if sub["target"].nunique() < 2 or len(sub) < 50:
                continue
            fairness[col][str(g)] = {
                "n": int(len(sub)),
                "prevalence": round(float(sub["target"].mean()), 3),
                "roc_auc": round(float(roc_auc_score(sub["target"], sub["p"])), 3),
                **at_threshold(sub["target"], sub["p"], threshold),
            }

    # Global importance on the test set.
    imp = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=SEED)
    importance = sorted(
        ({"feature": f, "importance": round(float(m), 4)} for f, m in zip(FEATURES, imp.importances_mean)),
        key=lambda d: -d["importance"],
    )

    # Final model on all data, for deployment.
    final = candidates()[best].fit(X, y)
    reference = {c: float(X[c].median()) for c in NUMERIC}
    reference.update({c: str(X[c].mode()[0]) for c in CATEGORICAL})

    joblib.dump(final, MODEL_DIR / "model.joblib")
    import base64
    (MODEL_DIR / "model.b64").write_text(base64.b64encode((MODEL_DIR / "model.joblib").read_bytes()).decode())
    meta = {
        "model": best,
        "version": "1.0.0",
        "trained_on": str(date.today()),
        "data": "NHANES 2009-2012 (R package NHANES), adults 18+, n=%d rows, %d participants"
        % (len(data), data["ID"].nunique()),
        "target": "Felt down, depressed or hopeless on several days or more in the past 2 weeks (PHQ-9 item 2)",
        "prevalence": round(float(y.mean()), 3),
        "threshold": round(threshold, 4),
        "cv": cv_results,
        "test": test,
        "fairness": fairness,
        "importance": importance,
        "reference": reference,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # Figures.
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    fpr, tpr, _ = roc_curve(yte, pte)
    ax[0].plot(fpr, tpr, color="#1f5f6b", lw=2, label=f"AUC = {test['roc_auc']}")
    ax[0].plot([0, 1], [0, 1], ls="--", color="#999")
    ax[0].set(xlabel="1 - specificity", ylabel="Sensitivity", title="ROC curve (test set)")
    ax[0].legend(loc="lower right")
    frac, mean_pred = calibration_curve(yte, pte, n_bins=10, strategy="quantile")
    ax[1].plot(mean_pred, frac, "o-", color="#c8964f", lw=2)
    ax[1].plot([0, 1], [0, 1], ls="--", color="#999")
    ax[1].set(xlabel="Predicted risk", ylabel="Observed proportion", title="Calibration (test set)")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "performance.png", dpi=150)

    top = importance[:10][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh([d["feature"] for d in top], [d["importance"] for d in top], color="#1f5f6b")
    ax.set(xlabel="Drop in AUC when shuffled", title="Most important features")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "importance.png", dpi=150)
    print("Saved model and reports.")


if __name__ == "__main__":
    main()
