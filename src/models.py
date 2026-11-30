"""Custom estimators.

OrdinalMonotoneXGB
    Visibility risk is ordered (High < Medium < Low visibility), and common sense says
    more activity should never make a profile *less* visible. A plain multi-class
    XGBoost ignores both facts and can learn zig-zag patterns ("5 new repos raises your
    risk"), which produce contradictory advice.

    This model fits two binary XGBoost models on the ordered thresholds
        P(visibility >= Medium)   and   P(visibility >= Low)
    each with monotonic constraints (e.g. more commits can only raise visibility),
    then combines them into the three class probabilities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from xgboost import XGBClassifier

def log1p_clip(a):
    """log(1 + x) for non-negative counts (picklable, unlike a lambda)."""
    return np.log1p(np.clip(a, 0, None))


# +1: more of this can only increase visibility; -1: can only decrease it; 0: free.
_DIRECTION_OVERRIDES = {
    "days_since_last_push": -1,
    "fork_pct": -1,
    "repo_gist_ratio": 0,
    "hireable": 0,
    "private_contribs_90d": 0,
    "private_contribs_1y": 0,
    "private_contribs_prev_1y": 0,
}


def visibility_directions(features: list[str]) -> list[int]:
    return [_DIRECTION_OVERRIDES.get(f, 1) for f in features]


class OrdinalMonotoneXGB(BaseEstimator, ClassifierMixin):
    """Ordinal 3-class classifier built from two monotone binary XGBoost models.

    Class 0 = lowest outcome (High risk) ... class 2 = highest (Low risk).
    `directions` are relative to the outcome: +1 means the feature can only push
    towards higher classes.
    """

    def __init__(self, directions=None, n_estimators=400, max_depth=5, learning_rate=0.05,
                 subsample=0.8, colsample_bytree=0.8, min_child_weight=5, random_state=42, n_jobs=-1):
        self.directions = directions
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _binary(self):
        cons = "(" + ",".join(str(int(d)) for d in self.directions) + ")" if self.directions else None
        return XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, subsample=self.subsample,
            colsample_bytree=self.colsample_bytree, min_child_weight=self.min_child_weight,
            monotone_constraints=cons, eval_metric="logloss",
            random_state=self.random_state, n_jobs=self.n_jobs)

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1, 2])
        self.ge1_ = self._binary().fit(X, (y >= 1).astype(int))
        self.ge2_ = self._binary().fit(X, (y >= 2).astype(int))
        return self

    def predict_proba(self, X):
        p1 = self.ge1_.predict_proba(X)[:, 1]
        p2 = np.minimum(self.ge2_.predict_proba(X)[:, 1], p1)   # keep P(>=Low) <= P(>=Medium)
        proba = np.column_stack([1 - p1, p1 - p2, p2])
        return proba / proba.sum(1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """(n, features, 3) contributions in log-odds.

        class 0 (High risk)  <- minus the contribution to P(>= Medium)
        class 2 (Low risk)   <- the contribution to P(>= Low)
        class 1 gets 0, so (class0 - class2) = total push towards High risk.
        """
        import shap
        s1 = shap.TreeExplainer(self.ge1_).shap_values(X)
        s2 = shap.TreeExplainer(self.ge2_).shap_values(X)
        out = np.zeros((len(X), X.shape[1], 3))
        out[:, :, 0] = -s1
        out[:, :, 2] = s2
        return out


class AtRiskModel:
    """Binary at-risk model with a tuned threshold; classes: 0 = At risk, 1 = Active."""

    def __init__(self, model, threshold: float):
        self.model, self.threshold = model, threshold
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):                      # y uses 0 = At risk, 1 = Active
        self.model.fit(X, (np.asarray(y) == 0).astype(int))
        return self

    def predict_proba(self, X):
        p = self.model.predict_proba(X)[:, 1]
        return np.column_stack([p, 1 - p])

    def predict(self, X):
        return np.where(self.model.predict_proba(X)[:, 1] >= self.threshold, 0, 1)

    def shap_values(self, X):
        from explain import contributions
        c = contributions(self.model, X)      # (n, f, 2): [:, :, 1] = towards at-risk
        return c[:, :, ::-1]                  # class 0 = at risk
