"""Per-feature contributions for the trained models.

Always returns an array of shape (n_rows, n_features, n_classes) in log-odds units.
    * Logistic Regression pipeline: exact linear SHAP, coef * standardised value.
    * OrdinalMonotoneXGB: its own SHAP decomposition (see models.py).
    * Other tree models: shap.TreeExplainer.
For binary models the two class columns are mirror images (-s, +s).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def contributions(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "shap_values"):                      # OrdinalMonotoneXGB
        return model.shap_values(X)
    if isinstance(model, Pipeline):
        Z = model[:-1].transform(X)                        # log1p + standardised (columns reordered)
        clf = model[-1]
        order = _transformed_order(model, list(X.columns))
        contrib = Z[:, :, None] * clf.coef_.T[None, :, :]  # (n, f, k)
        if contrib.shape[2] == 1:                          # binary: coef_ is for class 1
            contrib = np.concatenate([-contrib / 2, contrib / 2], axis=2)
        out = np.zeros_like(contrib)
        for new_i, orig_i in enumerate(order):
            out[:, orig_i, :] = contrib[:, new_i, :]
        return out
    import shap
    sv = shap.TreeExplainer(model).shap_values(X)
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    if sv.ndim == 2:                                       # binary XGBoost: log-odds of class 1
        sv = np.stack([-sv / 2, sv / 2], axis=-1)
    return sv


def _transformed_order(pipe: Pipeline, cols: list[str]) -> list[int]:
    ct = pipe.named_steps["log"]
    log_idx = list(ct.transformers_[0][2])
    rest = [i for i in range(len(cols)) if i not in log_idx]
    return log_idx + rest
