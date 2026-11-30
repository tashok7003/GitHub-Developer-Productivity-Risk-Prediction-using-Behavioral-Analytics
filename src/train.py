"""Train and evaluate the GitHub developer risk models.

Usage:
    python src/train.py --data dataset/developers_v3.csv --task visibility
    python src/train.py --data dataset/developers_v3.csv --task decline
    python src/train.py                         # v2 data (profile-only), visibility task

Model selection rules (decided before looking at test scores):
  * visibility: every model is benchmarked, but only models whose explanations are
    guaranteed to be sensible (Logistic Regression, monotonic ordinal XGBoost) can be
    deployed, because predict.py turns explanations into advice. Pick by CV macro-F1.
  * decline: binary and imbalanced (~18% at risk), so models are compared by CV PR-AUC
    and the decision threshold is tuned on out-of-fold training predictions to
    maximise F1 for the at-risk class. The test set is only used once, at the end.

Outputs (per task): models/<task model>.joblib and reports[/decline]/ with
metrics.json, classification_report.txt, confusion_matrix.png and SHAP plots.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from explain import contributions  # noqa: E402
from features import (LEAKY, NO_TOKEN_MODEL, PROFILE_ONLY_MODEL, SKEWED, TASKS, engineer, feature_list,  # noqa: E402
                      target_for)
from models import AtRiskModel, OrdinalMonotoneXGB, log1p_clip, visibility_directions  # noqa: E402

SEED = 42
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)


# ---------------------------------------------------------------- data
def load(path: Path, task: str, feature_set: str = "full"):
    df = pd.read_csv(path)
    n0 = len(df)
    if "type" in df:
        df = df[df["type"].eq("User")]          # drop bot accounts
    df = df.drop_duplicates(subset="developer" if "developer" in df else None)
    print(f"Loaded {n0:,} rows -> {len(df):,} after removing bots/duplicates")
    y, desc = target_for(task, df)
    keep = y.notna()
    if (~keep).any():
        print(f"{(~keep).sum():,} developers not eligible for this task (dropped)")
    df, y = df[keep], y[keep].astype(int)
    eng = engineer(df)
    feats = feature_list(eng, task, feature_set)
    leaks = set(feats) & set(LEAKY[task])
    assert not leaks, f"leaky columns in features: {leaks}"
    print(f"Task: {task} | Target: {desc}")
    print(f"{len(feats)} input features: {feats}")
    return eng[feats], y, desc


def linear(features: list[str], **lr_kwargs) -> Pipeline:
    skew_idx = [features.index(c) for c in SKEWED if c in features]
    prep = ColumnTransformer([("log", FunctionTransformer(log1p_clip),
                               skew_idx)], remainder="passthrough")
    return Pipeline([("log", prep), ("scale", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=3000, random_state=SEED, **lr_kwargs))])


def xgb(**kw) -> XGBClassifier:
    params = dict(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, n_jobs=-1, random_state=SEED)
    params.update(kw)
    return XGBClassifier(**params)


# ---------------------------------------------------------------- shared reporting
def save_plots(best, best_name, X_te, y_te, pred, short, reports: Path, risk_name: str):
    labels = [short[i] for i in sorted(short)]
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix(y_te, pred, labels=sorted(short)),
                           display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{best_name} - test confusion matrix\n(rows = true class)")
    fig.tight_layout(); fig.savefig(reports / "confusion_matrix.png", dpi=120); plt.close(fig)

    sample = X_te.sample(min(2000, len(X_te)), random_state=SEED)
    sv = contributions(best, sample)
    toward_risk = sv[:, :, 0] - sv[:, :, -1]          # push towards the risk class
    imp = pd.Series(np.abs(toward_risk).mean(0), index=X_te.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, max(4, 0.3 * min(len(imp), 20))))
    imp.tail(20).plot.barh(ax=ax, color="#4C72B0")
    ax.set_title(f"{best_name}: top drivers of '{risk_name}'")
    ax.set_xlabel("mean |contribution| (log-odds)")
    fig.tight_layout(); fig.savefig(reports / "shap_high_risk_drivers.png", dpi=120); plt.close(fig)
    try:
        import shap
        plt.figure()
        shap.summary_plot(toward_risk, sample, show=False, max_display=15)
        plt.title(f"What pushes a developer towards '{risk_name}'")
        plt.tight_layout(); plt.savefig(reports / "shap_summary_high_risk.png", dpi=120); plt.close()
    except Exception as e:
        print("SHAP summary plot skipped:", e)
    return imp.sort_values(ascending=False).round(4).head(20).to_dict()


# ---------------------------------------------------------------- visibility (3 ordered classes)
def train_visibility(X, y, feats, cfg):
    candidates = {
        "Baseline (majority class)": (DummyClassifier(strategy="most_frequent"), False),
        "Logistic Regression": (linear(feats), True),
        "Random Forest": (RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                                 n_jobs=-1, random_state=SEED), False),
        "XGBoost": (xgb(eval_metric="mlogloss"), False),
        "XGBoost (monotonic, ordinal)": (OrdinalMonotoneXGB(visibility_directions(feats)), True),
    }
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    results, fitted = {}, {}
    for name, (model, deployable) in candidates.items():
        oof = cross_val_predict(clone(model), X_tr, y_tr, cv=CV, method="predict_proba")
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)
        pred = proba.argmax(1)
        results[name] = {
            "deployable": deployable,
            "cv_accuracy": float(accuracy_score(y_tr, oof.argmax(1))),
            "cv_f1_macro": float(f1_score(y_tr, oof.argmax(1), average="macro")),
            "train_accuracy": float(accuracy_score(y_tr, model.predict(X_tr))),
            "test_accuracy": float(accuracy_score(y_te, pred)),
            "test_f1_macro": float(f1_score(y_te, pred, average="macro")),
            "test_roc_auc_ovr": float(roc_auc_score(y_te, proba, multi_class="ovr")),
        }
        fitted[name] = model
        r = results[name]
        print(f"{name:30s} CV acc {r['cv_accuracy']:.3f} | train {r['train_accuracy']:.3f} | "
              f"test acc {r['test_accuracy']:.3f} | F1 {r['test_f1_macro']:.3f} | "
              f"AUC {r['test_roc_auc_ovr']:.3f}{'' if deployable else '   (benchmark only)'}")

    best_name = max((n for n in results if results[n]["deployable"]),
                    key=lambda n: results[n]["cv_f1_macro"])
    best = fitted[best_name]
    pred = best.predict(X_te)
    names = cfg["classes"]
    report = classification_report(y_te, pred, target_names=[names[i] for i in range(3)])
    return best_name, best, results, report, X_te, y_te, pred, clone(candidates[best_name][0]), None


# ---------------------------------------------------------------- decline (binary, imbalanced)
def train_decline(X, y, feats, cfg):
    risk = (y == 0).astype(int)                       # 1 = at risk (the class we care about)
    X_tr, X_te, r_tr, r_te = train_test_split(X, risk, test_size=0.2, stratify=risk, random_state=SEED)
    spw = float((r_tr == 0).sum() / (r_tr == 1).sum())
    candidates = {
        "Baseline (prior)": DummyClassifier(strategy="prior"),
        "Logistic Regression (balanced)": linear(feats, class_weight="balanced"),
        "Random Forest (balanced)": RandomForestClassifier(n_estimators=400, min_samples_leaf=10,
                                                           class_weight="balanced", n_jobs=-1,
                                                           random_state=SEED),
        "XGBoost": xgb(max_depth=4, min_child_weight=10, n_estimators=300, eval_metric="logloss"),
        "XGBoost (weighted)": xgb(max_depth=4, min_child_weight=10, n_estimators=300,
                                  scale_pos_weight=spw, eval_metric="logloss"),
    }
    results, fitted, thresholds = {}, {}, {}
    for name, model in candidates.items():
        oof = cross_val_predict(clone(model), X_tr, r_tr, cv=CV, method="predict_proba")[:, 1]
        pr, rc, th = precision_recall_curve(r_tr, oof)
        f1s = 2 * pr * rc / (pr + rc + 1e-9)
        t = float(th[np.argmax(f1s[:-1])]) if len(th) > 1 else 0.5
        model.fit(X_tr, r_tr)
        p_te = model.predict_proba(X_te)[:, 1]
        pred = (p_te >= t).astype(int)
        results[name] = {
            "cv_pr_auc": float(average_precision_score(r_tr, oof)),
            "cv_roc_auc": float(roc_auc_score(r_tr, oof)) if oof.std() > 0 else 0.5,
            "threshold": t,
            "test_pr_auc": float(average_precision_score(r_te, p_te)),
            "test_roc_auc": float(roc_auc_score(r_te, p_te)) if p_te.std() > 0 else 0.5,
            "test_precision_at_risk": float(precision_score(r_te, pred, zero_division=0)),
            "test_recall_at_risk": float(recall_score(r_te, pred)),
            "test_f1_at_risk": float(f1_score(r_te, pred)),
            "test_accuracy": float(accuracy_score(r_te, pred)),
            "at_risk_rate": float(r_te.mean()),
        }
        fitted[name], thresholds[name] = model, t
        r = results[name]
        print(f"{name:32s} CV PR-AUC {r['cv_pr_auc']:.3f} | test PR-AUC {r['test_pr_auc']:.3f} "
              f"ROC {r['test_roc_auc']:.3f} | at-risk precision {r['test_precision_at_risk']:.3f} "
              f"recall {r['test_recall_at_risk']:.3f} F1 {r['test_f1_at_risk']:.3f}")
    print(f"(PR-AUC of random guessing = at-risk rate = {r_te.mean():.3f})")

    best_name = max((n for n in results if not n.startswith("Baseline")),
                    key=lambda n: results[n]["cv_pr_auc"])
    best, t = fitted[best_name], thresholds[best_name]

    # Wrap so that class 0 = At risk, class 1 = Active (matches TASKS["decline"]).
    model = AtRiskModel(best, t)
    pred = model.predict(X_te)
    y_te = 1 - r_te
    names = cfg["classes"]
    report = classification_report(y_te, pred, target_names=[names[0], names[1]])
    report += f"\nDecision threshold on P(at risk): {t:.3f} (tuned on out-of-fold training predictions)\n"
    return best_name, model, results, report, X_te, y_te, pred, AtRiskModel(clone(candidates[best_name]), t), t


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "dataset" / "developers_features_engineered.csv", type=Path)
    ap.add_argument("--task", choices=list(TASKS), default="visibility")
    ap.add_argument("--feature-set", choices=["full", "no-token"], default="full",
                    help="no-token: only signals GitHub's REST API returns without a token")
    args = ap.parse_args()
    cfg = TASKS[args.task]
    short = cfg["short"]
    (ROOT / "models").mkdir(exist_ok=True)
    reports = ROOT / cfg["report_dir"]
    reports.mkdir(parents=True, exist_ok=True)

    X, y, target = load(args.data, args.task, args.feature_set)
    feats = list(X.columns)
    model_file = cfg["model_file"]
    if args.task == "visibility" and args.feature_set == "no-token":
        model_file = NO_TOKEN_MODEL
        reports = ROOT / "reports" / "no_token"
        reports.mkdir(parents=True, exist_ok=True)
    elif args.task == "visibility" and "original_repos" not in feats:   # v2 profile-only data
        model_file = PROFILE_ONLY_MODEL
        reports = ROOT / "reports" / "v2"
        reports.mkdir(parents=True, exist_ok=True)
    print("Class balance:", {short[k]: v for k, v in y.value_counts(normalize=True).sort_index().round(3).items()})

    trainer = train_visibility if args.task == "visibility" else train_decline
    best_name, best, results, report, X_te, y_te, pred, unfitted, threshold = trainer(X, y, feats, cfg)
    print(f"\nSelected model: {best_name}\n{report}")
    drivers = save_plots(best, best_name, X_te, y_te, pred, short, reports, short[0])

    final = unfitted.fit(X, y)                # refit on all data for deployment
    bundle = {
        "task": args.task, "model": final, "model_name": best_name, "features": feats,
        "target": target, "class_names": cfg["classes"], "class_short": short,
        "threshold": threshold,
        "feature_set": args.feature_set,
        "needs_graphql": any(c.endswith(("_90d", "_1y")) or c in ("original_repos", "pinned_repos")
                             for c in feats),
        "train_rows": int(len(X)), "data_file": args.data.name,
        "test_metrics": results[best_name],
    }
    joblib.dump(bundle, ROOT / "models" / model_file, compress=3)
    json.dump({"task": args.task, "selected_model": best_name, "target": target, "features": feats,
               "models": results, "top_drivers": drivers, "n_rows": int(len(X)),
               "class_balance": {short[k]: int(v) for k, v in y.value_counts().sort_index().items()}},
              open(reports / "metrics.json", "w"), indent=2)
    (reports / "classification_report.txt").write_text(f"{best_name}\n{target}\n\n{report}")
    print(f"Saved models/{model_file} and {reports.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
