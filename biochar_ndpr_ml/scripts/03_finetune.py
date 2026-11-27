"""Step 3 - sample-weighted fine-tuning on your HNO3-water-hyacinth Nd/Pr data (slide 6).

Run:  python scripts/03_finetune.py                 # uses data/lab/lab_data.csv
      python scripts/03_finetune.py --demo          # uses the SYNTHETIC test file

What it does
  1. Splits YOUR lab data by biochar (leave-biochar-out), so every score answers
     "how well would we predict a char we have not made yet?".
  2. Compares strategies on the held-out lab rows:
       literature_only   base model, never sees lab data
       lab_only          trained on lab rows alone (the 'traditional approach', slide 3)
       weighted_w{N}     literature + lab rows with sample_weight = N (slide 6)
       warmstart         (CatBoost only) continue boosting the base model on lab rows
  3. Picks the strategy with the lowest RMSE, retrains it on everything, adds
     2.5 % / 97.5 % quantile models for the 95 % prediction interval, and checks
     how often that interval actually contained the measured value (coverage).

Writes outputs/models/ndpr_model.pkl, outputs/metrics/finetune_*.csv|json, outputs/figures/finetune_*.png
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bcml import config as C  # noqa: E402
from bcml import data as D  # noqa: E402
from bcml.evaluate import metrics_mg, oof_predict  # noqa: E402
from bcml.models import LOG_EPS, BCModel  # noqa: E402
from bcml.plots import SERIES, parity, plt  # noqa: E402


def warmstart_oof(base_params, backend, Xl, yl, Xlab, ylab, cv, groups, w, extra_iters=300):
    """CatBoost only: start from a literature model, keep boosting on lab rows."""
    pred = np.full(len(ylab), np.nan)
    base = BCModel(backend=backend, **base_params).fit(Xl, yl)
    for tr, te in cv.split(Xlab, ylab, groups):
        m = BCModel(backend=backend, **{**base_params, "iterations": extra_iters,
                                        "learning_rate": base_params["learning_rate"] / 2})
        m.fit(Xlab.iloc[tr], ylab[tr], sample_weight=np.full(len(tr), float(w)), init_model=base)
        pred[te] = m.predict(Xlab.iloc[te])
    return pred


def fit_strategy(strategy, params, backend, Xl, yl, Xlab, ylab, quantile=None):
    """Fit one strategy on all available rows (used for the final model)."""
    kw = dict(backend=backend, quantile=quantile, **params)
    if strategy == "literature_only":
        return BCModel(**kw).fit(Xl, yl)
    if strategy == "lab_only":
        return BCModel(**kw).fit(Xlab, ylab)
    if strategy.startswith("weighted_w"):
        w = float(strategy.removeprefix("weighted_w"))
        X = pd.concat([Xl, Xlab], ignore_index=True)
        y = np.concatenate([yl, ylab])
        sw = np.concatenate([np.ones(len(yl)), np.full(len(ylab), w)])
        return BCModel(**kw).fit(X, y, sample_weight=sw)
    if strategy == "warmstart":
        base = BCModel(**kw).fit(Xl, yl)
        m = BCModel(**{**kw, "iterations": 300, "learning_rate": params["learning_rate"] / 2})
        return m.fit(Xlab, ylab, sample_weight=np.full(len(ylab), 10.0), init_model=base)
    raise ValueError(strategy)


def oof_strategy(strategy, params, backend, Xl, yl, Xlab, ylab, cv, groups, quantile=None):
    model = BCModel(backend=backend, quantile=quantile, **params)
    if strategy == "literature_only":
        return model.fit(Xl, yl).predict(Xlab)
    if strategy == "lab_only":
        return oof_predict(model, Xlab, ylab, cv, groups)
    if strategy.startswith("weighted_w"):
        w = float(strategy.removeprefix("weighted_w"))
        return oof_predict(model, Xlab, ylab, cv, groups, sample_weight=np.full(len(ylab), w),
                           extra_train=(Xl, yl, np.ones(len(yl))))
    if strategy == "warmstart":
        return warmstart_oof(params, backend, Xl, yl, Xlab, ylab, cv, groups, w=10)
    raise ValueError(strategy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default=None, help="CSV in the lab template format")
    ap.add_argument("--demo", action="store_true", help="use the SYNTHETIC test data")
    args = ap.parse_args()

    if args.demo:
        lab_path, is_demo = C.LAB_DUMMY, True
    else:
        lab_path, is_demo = Path(args.lab) if args.lab else C.LAB_REAL, False
        if not lab_path.exists():
            sys.exit(f"No lab file at {lab_path}. Fill in {C.LAB_TEMPLATE.name}, save it as "
                     f"{C.LAB_REAL.name}, or run with --demo to test the code.")

    base = joblib.load(C.MODELS / "base_model.pkl")
    params, backend = base["params"], base["backend"]
    lit = pd.read_csv(C.LITERATURE_PARQUET)
    lab = D.load_lab(lab_path)
    lab.to_csv(C.LAB_PROCESSED, index=False)
    Xl, yl = lit[C.FEATURES], lit[C.TARGET].to_numpy()
    Xlab, ylab, mwlab = lab[C.FEATURES], lab[C.TARGET].to_numpy(), lab["molar_mass_g_mol"].to_numpy()
    groups = lab[C.GROUP_COL]
    n_groups = groups.nunique()
    if n_groups < 3:
        sys.exit(f"Need lab data from at least 3 different biochars for grouped validation (have {n_groups}).")
    cv = GroupKFold(n_splits=min(C.N_FOLDS, n_groups))

    print(f"{'DEMO (synthetic) ' if is_demo else ''}lab rows: {len(lab)}  biochars: {n_groups}  "
          f"metals: {sorted(lab['metal'].unique())}   backend: {backend}")

    strategies = ["literature_only", "lab_only"] + [f"weighted_w{w}" for w in C.LAB_WEIGHT_GRID]
    if backend == "catboost":
        strategies.append("warmstart")

    rows, preds = [], {}
    for s in strategies:
        p = oof_strategy(s, params, backend, Xl, yl, Xlab, ylab, cv, groups)
        preds[s] = p
        r = metrics_mg(ylab, p, mwlab)
        rows.append({"strategy": s, **r})
        print(f"  {s:<16} R2={r['R2']:6.3f}  RMSE={r['RMSE_mg_g']:6.2f} mg/g  MAE={r['MAE_mg_g']:6.2f}")
    res = pd.DataFrame(rows).sort_values("RMSE_mg_g").reset_index(drop=True)
    best = res.loc[0, "strategy"]
    print(f"\nBest strategy: {best}")

    # ---- interval coverage for the chosen strategy -----------------------------------
    lo = oof_strategy(best, params, backend, Xl, yl, Xlab, ylab, cv, groups, quantile=C.PI_LOWER)
    hi = oof_strategy(best, params, backend, Xl, yl, Xlab, ylab, cv, groups, quantile=C.PI_UPPER)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    coverage_raw = float(np.mean((ylab >= lo) & (ylab <= hi)))
    # Conformalised quantile regression (Romano et al. 2019), done in log space:
    # widen both bounds by the held-out error quantile so coverage is honest.
    L = lambda a: np.log10(np.clip(a, 0, None) + LOG_EPS)  # noqa: E731
    E = np.maximum(L(lo) - L(ylab), L(ylab) - L(hi))
    n = len(E)
    level = C.PI_UPPER - C.PI_LOWER
    cqr_offset = float(np.quantile(E, min(1.0, level * (1 + 1 / n))))
    lo_c = np.clip(10 ** (L(lo) - cqr_offset) - LOG_EPS, 0, None)
    hi_c = 10 ** (L(hi) + cqr_offset) - LOG_EPS
    coverage = float(np.mean((ylab >= lo_c) & (ylab <= hi_c)))
    width = float(np.median((hi_c - lo_c) * mwlab))
    print(f"95 % interval: raw quantile coverage {coverage_raw:.0%}; after conformal calibration "
          f"{coverage:.0%} (in-sample check, target 95 %), median width {width:.1f} mg/g")

    # ---- final models ------------------------------------------------------------------
    final = {q: fit_strategy(best, params, backend, Xl, yl, Xlab, ylab, quantile=qv)
             for q, qv in (("median", None), ("lower", C.PI_LOWER), ("upper", C.PI_UPPER))}
    bundle = {
        "kind": "ndpr_finetuned", "backend": backend, "params": params, "features": C.FEATURES,
        **final, "strategy": best, "ranges": D.suggested_ranges(lab),
        "ranges_literature": base["ranges"], "metals_trained": sorted(set(lab["metal"]) | set(lit["metal"])),
        "metrics": res.loc[0].to_dict(), "pi_coverage": coverage, "pi_coverage_raw": coverage_raw, "cqr_offset_log10": cqr_offset,
        "is_demo": is_demo,
        "trained_on": f"{base['trained_on']} + {len(lab)} lab rows from {lab_path.name}",
    }
    tag = "_DEMO" if is_demo else ""
    joblib.dump(bundle, C.MODELS / f"ndpr_model{tag}.pkl")
    res.to_csv(C.METRICS / f"finetune_strategies{tag}.csv", index=False)
    (C.METRICS / f"finetune_summary{tag}.json").write_text(json.dumps(
        {"lab_file": lab_path.name, "is_demo": is_demo, "best_strategy": best, "pi_coverage_raw": coverage_raw, "pi_coverage_calibrated": coverage,
         "cqr_offset_log10": cqr_offset,
         "pi_median_width_mg_g": width, "strategies": rows}, indent=2, default=float))

    # ---- figures -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, s, col in ((axes[0], "lab_only", SERIES[1]), (axes[1], best, SERIES[0])):
        r = res.set_index("strategy").loc[s]
        for k, metal in enumerate(sorted(lab["metal"].unique())):
            m = (lab["metal"] == metal).to_numpy()
            parity(ax, ylab[m] * mwlab[m], preds[s][m] * mwlab[m],
                   f"{s}  (R² = {r['R2']:.2f}, RMSE = {r['RMSE_mg_g']:.1f})",
                   color=SERIES[k], label=metal)
        ax.legend(frameon=False, loc="upper left")
    title = "Leave-biochar-out predictions on lab data"
    fig.suptitle(title + ("  -  SYNTHETIC DEMO DATA" if is_demo else ""), x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(C.FIGURES / f"finetune_parity{tag}.png")
    plt.close(fig)

    print(f"Saved outputs/models/ndpr_model{tag}.pkl")


if __name__ == "__main__":
    main()
