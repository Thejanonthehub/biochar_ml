"""Step 2 - pre-train the global base model on literature data (slides 5, 7, 8).

Run:  python scripts/02_train_base.py [--backend auto|catboost|sklearn] [--n-iter 25]

Validation is reported two ways:
  * random 80/20 split + random 5-fold CV  -> comparable with published papers
  * grouped 5-fold CV by biochar           -> honest estimate for a NEW biochar
    (e.g. your HNO3-water-hyacinth char). Rows of one biochar never sit on both
    sides of the split, so the model cannot score well by memorising a material.

Writes outputs/models/base_model.pkl, outputs/metrics/base_*.csv|json, outputs/figures/base_*.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bcml import config as C  # noqa: E402
from bcml import data as D  # noqa: E402
from bcml.evaluate import metrics_mg, oof_predict  # noqa: E402
from bcml.models import LOG_EPS, BCModel, OneHotWrapper, comparison_models, resolve_backend, sample_params  # noqa: E402
from bcml.plots import SERIES, parity, plt  # noqa: E402


def tune(X, y, mw, groups, backend, n_iter, seed):
    """Random search over the slide-7 ranges, scored by grouped-CV RMSE (mg/g)."""
    rng = np.random.default_rng(seed)
    cv = GroupKFold(n_splits=C.N_FOLDS)
    rows = []
    for i in range(n_iter):
        p = sample_params(rng)
        m = BCModel(backend=backend, **p)
        pred = oof_predict(m, X, y, cv, groups)
        s = metrics_mg(y, pred, mw)
        rows.append({**p, **s})
        print(f"  search {i + 1:>2}/{n_iter}  RMSE={s['RMSE_mg_g']:7.2f}  R2={s['R2']:.3f}  {p}")
    res = pd.DataFrame(rows).sort_values("RMSE_mg_g")
    best = res.iloc[0][list(C.SEARCH_SPACE)].to_dict()
    best["depth"], best["iterations"] = int(best["depth"]), int(best["iterations"])
    return best, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--n-iter", type=int, default=C.N_SEARCH_ITER)
    args = ap.parse_args()
    backend = resolve_backend(args.backend)
    for p in (C.MODELS, C.METRICS, C.FIGURES):
        p.mkdir(parents=True, exist_ok=True)

    lit = pd.read_csv(C.LITERATURE_PARQUET)
    X, y, mw, groups = lit[C.FEATURES], lit[C.TARGET].to_numpy(), lit["molar_mass_g_mol"].to_numpy(), lit[C.GROUP_COL]
    print(f"Backend: {backend}   rows: {len(lit)}   biochars: {groups.nunique()}")

    # ---- random 80/20 split (seed 42) --------------------------------------------
    idx_tr, idx_te = train_test_split(np.arange(len(lit)), test_size=C.TEST_SIZE, random_state=C.RANDOM_SEED)

    # ---- hyperparameter search on the training part only --------------------------
    t0 = time.time()
    print("\nHyperparameter search (grouped 5-fold CV on the 80 % training split):")
    best, search = tune(X.iloc[idx_tr].reset_index(drop=True), y[idx_tr], mw[idx_tr],
                        groups.iloc[idx_tr].reset_index(drop=True), backend, args.n_iter, C.RANDOM_SEED)
    search.to_csv(C.METRICS / "base_hyperparameter_search.csv", index=False)
    print(f"Best: {best}  ({time.time() - t0:.0f}s)")

    # ---- model comparison under three protocols -----------------------------------
    candidates = {f"{'CatBoost' if backend == 'catboost' else 'HistGB (CatBoost stand-in)'} - tuned":
                  BCModel(backend=backend, **best)}
    candidates.update({k: OneHotWrapper(v) for k, v in comparison_models().items()})

    rows, test_preds, grouped_preds = [], {}, {}
    for name, model in candidates.items():
        m = clone(model)
        m.fit(X.iloc[idx_tr], y[idx_tr])
        p_te = m.predict(X.iloc[idx_te])
        test_preds[name] = p_te
        r_test = metrics_mg(y[idx_te], p_te, mw[idx_te])
        p_rand = oof_predict(model, X, y, KFold(C.N_FOLDS, shuffle=True, random_state=C.RANDOM_SEED))
        r_rand = metrics_mg(y, p_rand, mw)
        p_grp = oof_predict(model, X, y, GroupKFold(C.N_FOLDS), groups)
        grouped_preds[name] = p_grp
        r_grp = metrics_mg(y, p_grp, mw)
        rows.append({"model": name,
                     "test_R2": r_test["R2"], "test_RMSE": r_test["RMSE_mg_g"], "test_MAE": r_test["MAE_mg_g"],
                     "cv5_random_R2": r_rand["R2"], "cv5_random_RMSE": r_rand["RMSE_mg_g"],
                     "cv5_grouped_R2": r_grp["R2"], "cv5_grouped_RMSE": r_grp["RMSE_mg_g"],
                     "cv5_grouped_R2_log": r_grp["R2_log"]})
        print(f"{name:<32} test R2={r_test['R2']:.3f}  random-CV R2={r_rand['R2']:.3f}  "
              f"grouped-CV R2={r_grp['R2']:.3f}")
    comp = pd.DataFrame(rows)
    comp.to_csv(C.METRICS / "base_model_comparison.csv", index=False)

    # ---- figures ------------------------------------------------------------------
    main_name = list(candidates)[0]
    to_mg = lambda a, i: a * mw[i]  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    parity(axes[0], to_mg(y[idx_te], idx_te), to_mg(test_preds[main_name], idx_te),
           f"Random 80/20 test split  (R² = {comp.loc[0, 'test_R2']:.2f})")
    allidx = np.arange(len(y))
    parity(axes[1], to_mg(y, allidx), to_mg(grouped_preds[main_name], allidx),
           f"Leave-biochar-out CV  (R² = {comp.loc[0, 'cv5_grouped_R2']:.2f})", color=SERIES[1])
    fig.suptitle(f"{main_name}: U(VI) on acid-modified biochar (Sun et al. data)", x=0.02, ha="left",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "base_parity.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    data = [to_mg(y[idx_te], idx_te)] + [to_mg(test_preds[k], idx_te) for k in candidates]
    labels = ["Measured"] + [k.replace(" (CatBoost stand-in)", "\n(CatBoost stand-in)").replace(" - tuned", "")
                             for k in candidates]
    parts = ax.violinplot(data, showmedians=True, showextrema=True)
    for b in parts["bodies"]:
        b.set_facecolor(SERIES[0]); b.set_alpha(0.25); b.set_edgecolor(SERIES[0])
    for k in ("cmedians", "cmins", "cmaxes", "cbars"):
        parts[k].set_color("#52514e"); parts[k].set_linewidth(1)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
    ax.set_ylabel("qe (mg/g)")
    ax.set_title("Distribution of measured vs predicted qe on the 20 % test split", loc="left")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "base_prediction_distributions.png")
    plt.close(fig)

    # ---- final models on ALL literature data (mean + 95 % interval) -----------------
    final = BCModel(backend=backend, **best).fit(X, y)
    lower = BCModel(backend=backend, quantile=C.PI_LOWER, **best).fit(X, y)
    upper = BCModel(backend=backend, quantile=C.PI_UPPER, **best).fit(X, y)
    # Conformal calibration of the 95 % interval with leave-biochar-out errors (log space)
    gcv = GroupKFold(C.N_FOLDS)
    lo = oof_predict(BCModel(backend=backend, quantile=C.PI_LOWER, **best), X, y, gcv, groups)
    hi = oof_predict(BCModel(backend=backend, quantile=C.PI_UPPER, **best), X, y, gcv, groups)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    L = lambda a: np.log10(np.clip(a, 0, None) + LOG_EPS)  # noqa: E731
    E = np.maximum(L(lo) - L(y), L(y) - L(hi))
    cov_raw = float(np.mean((y >= lo) & (y <= hi)))
    cqr_offset = float(np.quantile(E, min(1.0, (C.PI_UPPER - C.PI_LOWER) * (1 + 1 / len(E)))))
    print(f"95 % interval (leave-biochar-out): raw coverage {cov_raw:.0%}; conformal offset "
          f"{cqr_offset:.3f} log10 units applied")
    bundle = {
        "kind": "base", "cqr_offset_log10": cqr_offset, "pi_coverage_raw": cov_raw, "backend": backend, "params": best, "features": C.FEATURES,
        "median": final, "lower": lower, "upper": upper,
        "ranges": D.suggested_ranges(lit), "metals_trained": sorted(lit["metal"].unique()),
        "metrics": comp.iloc[0].to_dict(), "is_demo": False,
        "trained_on": "Sun et al. U(VI) on acid-modified biochar (589 rows)",
    }
    joblib.dump(bundle, C.MODELS / "base_model.pkl")
    (C.METRICS / "base_summary.json").write_text(json.dumps(
        {"backend": backend, "best_params": best, "rows": len(lit),
         "biochars": int(groups.nunique()), "comparison": rows}, indent=2, default=float))
    print(f"\nSaved {C.MODELS.relative_to(C.ROOT)}/base_model.pkl and figures in "
          f"{C.FIGURES.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
