"""Model wrapper: CatBoost when installed, scikit-learn HistGradientBoosting otherwise.

Both backends share one interface (fit / predict, sample_weight, quantile loss,
log-transformed target), so every script works on any machine. CatBoost is the
method in the project plan; the scikit-learn backend is a stand-in with the same
kind of algorithm (gradient-boosted trees with native categorical support).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor

from . import config as C

try:  # optional
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except Exception:  # pragma: no cover
    HAS_CATBOOST = False

LOG_EPS = 1e-3  # mmol/g; keeps log() finite for qe = 0


def resolve_backend(backend: str = "auto") -> str:
    if backend == "auto":
        return "catboost" if HAS_CATBOOST else "sklearn"
    if backend == "catboost" and not HAS_CATBOOST:
        raise ImportError("CatBoost is not installed. Run: pip install catboost  (or use --backend sklearn)")
    return backend


class BCModel(BaseEstimator, RegressorMixin):
    """Gradient-boosted tree regressor for qe (mmol/g).

    Parameters follow CatBoost naming (slide 7): learning_rate, depth,
    l2_leaf_reg, iterations. `quantile=None` gives the mean model (RMSE loss);
    `quantile=0.025` / `0.975` give the prediction-interval bounds.
    """

    def __init__(self, backend="auto", features=None, cat_features=None,
                 log_target=True, quantile=None, learning_rate=0.05, depth=6,
                 l2_leaf_reg=3.0, iterations=800, random_state=C.RANDOM_SEED, log_eps=None):
        self.backend = backend
        self.features = features
        self.cat_features = cat_features
        self.log_target = log_target
        self.quantile = quantile
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.iterations = iterations
        self.random_state = random_state
        self.log_eps = log_eps

    # ---------------------------------------------------------------- helpers
    def _feats(self):
        # after fitting: only the features that had at least one value in the training data
        if hasattr(self, "used_features_"):
            return list(self.used_features_)
        return list(self.features or C.FEATURES)

    def _cats(self):
        return [c for c in (self.cat_features if self.cat_features is not None else C.CATEGORICAL)
                if c in self._feats()]

    def _eps(self):
        return LOG_EPS if getattr(self, "log_eps", None) is None else self.log_eps

    def _fwd(self, y):
        y = np.asarray(y, dtype=float)
        return np.log10(np.clip(y, 0, None) + self._eps()) if self.log_target else y

    def _inv(self, z):
        return np.clip(10 ** z - self._eps(), 0, None) if self.log_target else z

    def _encode_sklearn(self, X: pd.DataFrame, fit: bool) -> np.ndarray:
        X = X[self._feats()].copy()
        if fit:
            self.categories_ = {c: sorted(X[c].astype(str).unique()) for c in self._cats()}
        for c in self._cats():
            lookup = {v: i for i, v in enumerate(self.categories_[c])}
            # unseen category -> NaN (treated as 'missing' by HistGB)
            X[c] = X[c].astype(str).map(lookup).astype(float)
        return X.to_numpy(dtype=float)

    # ---------------------------------------------------------------- API
    def fit(self, X: pd.DataFrame, y, sample_weight=None, init_model=None):
        self.backend_ = resolve_backend(self.backend)
        if hasattr(self, "used_features_"):
            del self.used_features_
        allf = list(self.features or C.FEATURES)
        if isinstance(init_model, BCModel) and hasattr(init_model, "used_features_"):
            self.used_features_ = list(init_model.used_features_)   # continuation must keep the same columns
        else:
            self.used_features_ = [f for f in allf if X[f].notna().any()]   # all-empty columns are ignored
        z = self._fwd(y)
        if self.backend_ == "catboost":
            loss = "RMSE" if self.quantile is None else f"Quantile:alpha={self.quantile}"
            self.model_ = CatBoostRegressor(
                loss_function=loss, learning_rate=self.learning_rate, depth=int(self.depth),
                l2_leaf_reg=self.l2_leaf_reg, iterations=int(self.iterations),
                random_seed=self.random_state, verbose=0, allow_writing_files=False,
                cat_features=self._cats(),
            )
            Xc = X[self._feats()].copy()
            for c in self._cats():
                Xc[c] = Xc[c].astype(str)
            init = init_model.model_ if isinstance(init_model, BCModel) else init_model
            self.model_.fit(Xc, z, sample_weight=sample_weight, init_model=init)
        else:
            cats = self._cats()
            mask = [f in cats for f in self._feats()]
            kw = dict(loss="squared_error") if self.quantile is None else dict(loss="quantile", quantile=self.quantile)
            self.model_ = HistGradientBoostingRegressor(
                learning_rate=self.learning_rate, max_depth=int(self.depth),
                l2_regularization=self.l2_leaf_reg, max_iter=int(self.iterations),
                min_samples_leaf=10, categorical_features=mask if any(mask) else None,
                early_stopping=False, random_state=self.random_state, **kw,
            )
            self.model_.fit(self._encode_sklearn(X, fit=True), z, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.backend_ == "catboost":
            Xc = X[self._feats()].copy()
            for c in self._cats():
                Xc[c] = Xc[c].astype(str)
            z = self.model_.predict(Xc)
        else:
            z = self.model_.predict(self._encode_sklearn(X, fit=False))
        return self._inv(z)


def sample_params(rng: np.random.Generator) -> dict:
    """One random draw from the slide-7 search space."""
    s = C.SEARCH_SPACE
    lo, hi = s["learning_rate"]
    return {
        "learning_rate": float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
        "depth": int(rng.integers(s["depth"][0], s["depth"][1] + 1)),
        "l2_leaf_reg": float(rng.uniform(*s["l2_leaf_reg"])),
        "iterations": int(rng.integers(s["iterations"][0], s["iterations"][1] + 1)),
    }


# --------------------------------------------------------------------------
# Comparison models (slide 5). Non-native-categorical models get one-hot input.
# --------------------------------------------------------------------------
def comparison_models(seed=C.RANDOM_SEED) -> dict:
    from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor,
                                  GradientBoostingRegressor, RandomForestRegressor)
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=seed, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=600, max_depth=4, learning_rate=0.05, random_state=seed),
        "AdaBoost": AdaBoostRegressor(n_estimators=300, learning_rate=0.05, random_state=seed),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=800, max_depth=6, learning_rate=0.05, random_state=seed)
    except Exception:
        pass
    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = LGBMRegressor(n_estimators=800, learning_rate=0.05, random_state=seed, verbose=-1)
    except Exception:
        pass
    return models


class OneHotWrapper(BaseEstimator, RegressorMixin):
    """Wrap any sklearn regressor: one-hot the categoricals, log-transform target."""

    def __init__(self, estimator, features=None, log_target=True):
        self.estimator = estimator
        self.features = features
        self.log_target = log_target

    def _X(self, X, fit):
        X = pd.get_dummies(X[list(self.features or C.FEATURES)], columns=[c for c in C.CATEGORICAL
                                                                          if c in (self.features or C.FEATURES)])
        if fit:
            self.columns_ = X.columns
        return X.reindex(columns=self.columns_, fill_value=0).astype(float)

    def fit(self, X, y, sample_weight=None):
        z = np.log10(np.asarray(y, float) + LOG_EPS) if self.log_target else np.asarray(y, float)
        self.est_ = clone(self.estimator)
        self.est_.fit(self._X(X, True), z, sample_weight=sample_weight)
        return self

    def predict(self, X):
        z = self.est_.predict(self._X(X, False))
        return np.clip(10 ** z - LOG_EPS, 0, None) if self.log_target else z
