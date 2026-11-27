"""Metrics and cross-validation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import config as C


def metrics_mg(y_true_mmol, y_pred_mmol, molar_mass) -> dict:
    """R2 / RMSE / MAE reported in mg/g of the metal (the unit chemists use)."""
    mw = np.asarray(molar_mass, float)
    yt, yp = np.asarray(y_true_mmol) * mw, np.asarray(y_pred_mmol) * mw
    return {
        "R2": r2_score(yt, yp),
        "RMSE_mg_g": float(np.sqrt(mean_squared_error(yt, yp))),
        "MAE_mg_g": mean_absolute_error(yt, yp),
        "R2_log": r2_score(np.log10(yt + 1e-3), np.log10(np.clip(yp, 0, None) + 1e-3)),
        "n": len(yt),
    }


def oof_predict(model, X: pd.DataFrame, y, splitter, groups=None, sample_weight=None,
                extra_train=None) -> np.ndarray:
    """Out-of-fold predictions.

    extra_train: optional (X_extra, y_extra, w_extra) always added to every
    training fold (used for fine-tuning: literature rows are always available,
    only the lab rows are split).
    """
    y = np.asarray(y, float)
    pred = np.full(len(y), np.nan)
    for tr, te in splitter.split(X, y, groups):
        Xtr, ytr = X.iloc[tr], y[tr]
        wtr = None if sample_weight is None else np.asarray(sample_weight)[tr]
        if extra_train is not None:
            Xe, ye, we = extra_train
            Xtr = pd.concat([Xe, Xtr], ignore_index=True)
            ytr = np.concatenate([ye, ytr])
            wtr = np.concatenate([we, wtr if wtr is not None else np.ones(len(tr))])
        m = clone(model)
        m.fit(Xtr, ytr, sample_weight=wtr)
        pred[te] = m.predict(X.iloc[te])
    return pred
