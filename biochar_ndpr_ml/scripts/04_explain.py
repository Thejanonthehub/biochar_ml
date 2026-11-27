"""Step 4 - explain the model: SHAP (if installed), permutation importance, PDP/ICE (slides 9-11).

Run:  python scripts/04_explain.py --model base            # literature model
      python scripts/04_explain.py --model ndpr            # your fine-tuned model
      python scripts/04_explain.py --model ndpr_DEMO       # model trained on synthetic data

Explanations are computed over the rows the model is meant to describe:
literature rows for the base model, LAB rows for the fine-tuned model, so the
curves describe your HNO3-water-hyacinth system rather than uranium chars.

Note: the models predict log10(qe), so SHAP values are in log10 units:
+0.30 means "about doubles qe", -0.30 "about halves it".
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bcml import config as C  # noqa: E402
from bcml.models import LOG_EPS  # noqa: E402
from bcml.plots import INK2, SERIES, plt  # noqa: E402

PDP_FEATURES = ["ph", "pyro_temp_C", "acid_conc_mol_L", "o_c_mass_ratio",
                "ssa_m2_g", "ph_pzc", "c0_mmol_L", "dose_g_L"]
LABELS = {"ph": "Solution pH", "pyro_temp_C": "Pyrolysis temperature (°C)",
          "acid_conc_mol_L": "Acid concentration (mol/L)", "o_c_mass_ratio": "O/C (mass ratio)",
          "ssa_m2_g": "Surface area (m²/g)", "ph_pzc": "pH at zero charge",
          "c0_mmol_L": "Initial concentration (mmol/L)", "dose_g_L": "Dose (g/L)"}


def log_pred(model, X):
    return np.log10(model.predict(X) + LOG_EPS)


def permutation_importance(model, X, n_repeats=10, seed=C.RANDOM_SEED):
    rng = np.random.default_rng(seed)
    base = log_pred(model, X)
    out = {}
    for col in model.features or C.FEATURES:
        if X[col].nunique() <= 1:
            continue                      # constant here (e.g. metal descriptors) -> no information
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            deltas.append(np.mean(np.abs(log_pred(model, Xp) - base)))
        out[col] = (np.mean(deltas), np.std(deltas))
    return pd.DataFrame(out, index=["mean", "std"]).T.sort_values("mean")


def pdp(model, X, col, mw, n=25):
    lo, hi = X[col].quantile([0.02, 0.98])
    grid = np.linspace(lo, hi, n) if X[col].nunique() > n else np.sort(X[col].unique())
    ice = np.empty((len(X), len(grid)))
    for j, v in enumerate(grid):
        Xg = X.copy()
        Xg[col] = v
        ice[:, j] = model.predict(Xg) * mw
    return grid, ice


def try_shap(model, X, tag):
    try:
        import shap
    except Exception:
        print("SHAP not installed - skipped (pip install shap). Permutation importance + PDP still produced.")
        return
    if model.backend_ == "catboost":
        from catboost import Pool
        Xc = X[model._feats()].copy()
        for c in model._cats():
            Xc[c] = Xc[c].astype(str)
        sv = shap.TreeExplainer(model.model_).shap_values(Pool(Xc, cat_features=model._cats()))
        Xshow = Xc
    else:
        Xn = pd.DataFrame(model._encode_sklearn(X, fit=False), columns=model._feats())
        sv = shap.TreeExplainer(model.model_).shap_values(Xn.to_numpy())
        Xshow = Xn
    keep = [i for i, c in enumerate(Xshow.columns) if Xshow[c].nunique() > 1]
    plt.figure()
    shap.summary_plot(sv[:, keep], Xshow.iloc[:, keep], show=False, max_display=12)
    plt.title("SHAP values (log10 qe units)", loc="left")
    plt.tight_layout()
    plt.savefig(C.FIGURES / f"explain_{tag}_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
    pd.DataFrame(sv, columns=Xshow.columns).to_csv(C.METRICS / f"explain_{tag}_shap_values.csv", index=False)
    print(f"SHAP beeswarm -> outputs/figures/explain_{tag}_shap_beeswarm.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base", help="base | ndpr | ndpr_DEMO")
    args = ap.parse_args()
    fname = "base_model.pkl" if args.model == "base" else f"{args.model.replace('ndpr', 'ndpr_model')}.pkl"
    bundle = joblib.load(C.MODELS / fname)
    model = bundle["median"]
    if bundle["kind"] == "base":
        df = pd.read_csv(C.LITERATURE_PARQUET)
        where = "literature rows (U on acid-modified biochar)"
    else:
        df = pd.read_csv(C.LAB_PROCESSED)
        where = "lab rows" + (" - SYNTHETIC DEMO DATA" if bundle["is_demo"] else "")
    X, mw = df[C.FEATURES], df["molar_mass_g_mol"].to_numpy()
    tag = args.model

    # ---- permutation importance ------------------------------------------------------
    imp = permutation_importance(model, X)
    imp.to_csv(C.METRICS / f"explain_{tag}_permutation_importance.csv")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 1.2))
    ax.barh(imp.index, imp["mean"], xerr=imp["std"], color=SERIES[0], height=0.6,
            error_kw={"ecolor": INK2, "lw": 1})
    ax.set_xlabel("Mean |change in log10 qe| when the feature is shuffled")
    ax.set_title(f"Permutation importance - {where}", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(C.FIGURES / f"explain_{tag}_permutation_importance.png")
    plt.close(fig)

    # ---- PDP / ICE -----------------------------------------------------------------------
    feats = [f for f in PDP_FEATURES if X[f].nunique() > 1]
    ncol = 4
    nrow = int(np.ceil(len(feats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.1 * nrow), squeeze=False)
    unit = "qe (mg/g)"
    for ax, f in zip(axes.flat, feats):
        grid, ice = pdp(model, X, f, mw)
        q25, q75 = np.percentile(ice, [25, 75], axis=0)
        ax.fill_between(grid, q25, q75, color=SERIES[0], alpha=0.18, linewidth=0, label="ICE 25-75 %")
        ax.plot(grid, ice.mean(axis=0), color=SERIES[0], label="Partial dependence")
        ax.set_xlabel(LABELS.get(f, f)); ax.set_ylabel(unit)
        rug = X[f].to_numpy()
        ax.plot(rug, np.full(len(rug), ax.get_ylim()[0]), "|", color=INK2, ms=6, alpha=0.4)
    for ax in list(axes.flat)[len(feats):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Partial dependence (average predicted qe) over {where}", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(C.FIGURES / f"explain_{tag}_pdp.png")
    plt.close(fig)
    print(f"Permutation importance + PDP -> outputs/figures/explain_{tag}_*.png")

    try:
        try_shap(model, X, tag)
    except Exception as e:  # SHAP support differs between versions/backends
        print(f"SHAP step failed ({type(e).__name__}: {e}). Permutation importance + PDP are still valid.")


if __name__ == "__main__":
    main()
