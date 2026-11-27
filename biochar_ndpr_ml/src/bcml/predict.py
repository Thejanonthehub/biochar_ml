"""Inference engine used by the GUI (and usable from any script or notebook).

    from bcml.predict import load_bundle, predict_qe
    b = load_bundle()                      # fine-tuned model if present, else base
    out = predict_qe(b, inputs, metal="Nd")
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from .models import LOG_EPS


def available_models() -> dict:
    """Name -> path for every saved model bundle, best first."""
    order = ["ndpr_model.pkl", "ndpr_model_DEMO.pkl", "base_model.pkl"]
    return {p: C.MODELS / p for p in order if (C.MODELS / p).exists()}


def load_bundle(path=None) -> dict:
    if path is None:
        models = available_models()
        if not models:
            raise FileNotFoundError("No trained model found. Run scripts 01 and 02 first.")
        path = next(iter(models.values()))
    return joblib.load(path)


def build_row(inputs: dict, metal: str) -> pd.DataFrame:
    """inputs: the 15 GUI features in natural units; C0 may be given as c0_mg_L."""
    row = dict(inputs)
    row["metal"] = metal
    df = pd.DataFrame([row])
    df = D.add_metal_descriptors(df)
    if "c0_mmol_L" not in df or pd.isna(df.loc[0, "c0_mmol_L"]):
        df["c0_mmol_L"] = df["c0_mg_L"] / df["molar_mass_g_mol"]
    df["acid_type"] = df["acid_type"].astype(str)
    return df


def range_warnings(bundle: dict, inputs: dict, metal: str) -> list[str]:
    warns = []
    if metal not in bundle.get("metals_trained", []):
        warns.append(f"The model has never seen {metal}. Treat the number as a rough guess.")
    mw = D.metal_table().loc[metal, "molar_mass_g_mol"]
    for col, rng in bundle["ranges"].items():
        if isinstance(rng, list):                     # categorical
            v = str(inputs.get(col))
            if v not in rng:
                warns.append(f"{col} = '{v}' was not in the training data (seen: {', '.join(rng)}).")
            continue
        lo, hi, _ = rng
        v = inputs.get(col)
        if col == "c0_mmol_L":
            v = inputs.get("c0_mmol_L", inputs.get("c0_mg_L", np.nan) / mw)
        if v is None or pd.isna(v):
            continue
        if v < lo or v > hi:
            warns.append(f"{col} = {v:.4g} is outside the suggested range {lo:.4g} - {hi:.4g}; "
                         "the model is extrapolating.")
    return warns


def predict_qe(bundle: dict, inputs: dict, metal: str) -> dict:
    df = build_row(inputs, metal)
    X = df[bundle["features"]]
    mw = float(df.loc[0, "molar_mass_g_mol"])
    med = float(bundle["median"].predict(X)[0])
    lo = float(bundle["lower"].predict(X)[0])
    hi = float(bundle["upper"].predict(X)[0])
    lo, hi = min(lo, hi, med), max(lo, hi, med)
    off = float(bundle.get("cqr_offset_log10", 0.0))
    lo = max(10 ** (np.log10(lo + LOG_EPS) - off) - LOG_EPS, 0.0)
    hi = 10 ** (np.log10(hi + LOG_EPS) + off) - LOG_EPS
    return {
        "qe_mg_g": med * mw, "lower_mg_g": lo * mw, "upper_mg_g": hi * mw,
        "qe_mmol_g": med, "warnings": range_warnings(bundle, inputs, metal),
    }
