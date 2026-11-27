"""Phase 1, step 2 - train and test the general metal-biochar model.

Run:  python scripts/11_phase1_train.py [--backend auto|catboost|sklearn] [--n-iter 15]

Three honest tests (all on log10 uptake in mmol/g, so metals of very different capacity are comparable):
  A. leave-biochar-out   5-fold CV grouped by biochar   -> does it generalise to a NEW biochar?
  B. leave-one-metal-out train on 4 metals, predict the 5th -> do ion descriptors let it handle a NEW metal?
                         compared with (i) the same model WITHOUT ion descriptors, (ii) a naive baseline
  C. leave-one-source-out train on one lab's data, predict the other lab's
Writes outputs/phase1/ (report, metrics, figures) and outputs/models/phase1_model.pkl
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bcml import config as C  # noqa: E402
from bcml import phases as P  # noqa: E402
from bcml.models import BCModel, resolve_backend, sample_params  # noqa: E402
from bcml.plots import INK2, SERIES, plt  # noqa: E402

OUT = C.OUT / "phase1"
warnings.filterwarnings("ignore", message="An input array is constant")
NO_ION = [f for f in P.PHASE_FEATURES if f not in P.ION_FEATURES]


def L(y):
    return np.log10(np.clip(np.asarray(y, float), 0, None) + P.LOG_EPS)


def scores(y, p):
    a, b = L(y), L(p)
    res = a - b
    r2 = 1 - np.sum(res ** 2) / np.sum((a - a.mean()) ** 2) if len(a) > 1 and np.var(a) > 0 else np.nan
    sp = pd.Series(a).corr(pd.Series(b), method="spearman") if (len(a) > 2 and np.std(b) > 0) else np.nan
    return {"R2_log": r2, "RMSE_log": float(np.sqrt(np.mean(res ** 2))), "spearman": sp,
            "median_factor_error": float(10 ** np.median(np.abs(res))), "bias_log": float(np.mean(b - a)),
            "n": len(a)}


def oof(model, X, y, splits):
    pred = np.full(len(y), np.nan)
    for tr, te in splits:
        m = clone(model).fit(X.iloc[tr], y[tr])
        pred[te] = m.predict(X.iloc[te])
    return pred


def make(backend, params, features, quantile=None):
    return BCModel(backend=backend, features=features, cat_features=[], log_eps=P.LOG_EPS,
                   quantile=quantile, **params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--n-iter", type=int, default=15)
    args = ap.parse_args()
    backend = resolve_backend(args.backend)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(P.PHASE1_CSV)
    X, y = df[P.PHASE_FEATURES], df[P.TARGET].to_numpy()
    groups, metals = df[P.GROUP], df["metal"]
    gkf = list(GroupKFold(C.N_FOLDS).split(X, y, groups))
    print(f"Backend {backend} | {len(df)} rows | {groups.nunique()} biochars | metals {sorted(metals.unique())}")

    # ---- hyperparameter search (leave-biochar-out) ---------------------------------------
    rng = np.random.default_rng(C.RANDOM_SEED)
    best, best_rmse, log = None, np.inf, []
    for i in range(args.n_iter):
        prm = sample_params(rng)
        s = scores(y, oof(make(backend, prm, P.PHASE_FEATURES), X, y, gkf))
        log.append({**prm, **s})
        print(f"  search {i + 1:>2}/{args.n_iter}  RMSE_log={s['RMSE_log']:.3f}  R2_log={s['R2_log']:.3f}")
        if s["RMSE_log"] < best_rmse:
            best, best_rmse = prm, s["RMSE_log"]
    pd.DataFrame(log).to_csv(OUT / "hyperparameter_search.csv", index=False)
    print("best:", best)

    # ---- A. leave-biochar-out ---------------------------------------------------------------
    full = make(backend, best, P.PHASE_FEATURES)
    pA = oof(full, X, y, gkf)
    A = [{"metal": "ALL", **scores(y, pA)}] + [{"metal": m, **scores(y[metals == m], pA[metals == m])}
                                               for m in sorted(metals.unique())]
    A = pd.DataFrame(A)

    # ---- B. leave-one-metal-out -------------------------------------------------------------
    rows = []
    for m in sorted(metals.unique()):
        tr, te = np.where(metals != m)[0], np.where(metals == m)[0]
        p_full = clone(full).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        p_noion = clone(make(backend, best, NO_ION)).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        p_base = np.full(len(te), 10 ** np.median(L(y[tr])))
        for name, p in (("with ion descriptors", p_full), ("without ion descriptors", p_noion),
                        ("naive baseline (median)", p_base)):
            rows.append({"held_out_metal": m, "model": name, **scores(y[te], p)})
    B = pd.DataFrame(rows)

    # ---- C. leave-one-source-out ------------------------------------------------------------
    rows = []
    for s in sorted(df["source"].unique()):
        tr, te = np.where(df["source"] != s)[0], np.where(df["source"] == s)[0]
        p = clone(full).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        rows.append({"trained_on": df["source"].iloc[tr[0]], "tested_on": s, **scores(y[te], p)})
    Cc = pd.DataFrame(rows)

    # ---- final models + conformal 95 % interval (leave-biochar-out residuals) ----------------
    final = clone(full).fit(X, y)
    lo_oof = oof(make(backend, best, P.PHASE_FEATURES, C.PI_LOWER), X, y, gkf)
    hi_oof = oof(make(backend, best, P.PHASE_FEATURES, C.PI_UPPER), X, y, gkf)
    lo_oof, hi_oof = np.minimum(lo_oof, hi_oof), np.maximum(lo_oof, hi_oof)
    E = np.maximum(L(lo_oof) - L(y), L(y) - L(hi_oof))
    cqr = float(np.quantile(E, min(1.0, (C.PI_UPPER - C.PI_LOWER) * (1 + 1 / len(E)))))
    cov_raw = float(np.mean((y >= lo_oof) & (y <= hi_oof)))
    bundle = {"kind": "phase1", "backend": backend, "params": best, "features": P.PHASE_FEATURES,
              "median": final,
              "lower": make(backend, best, P.PHASE_FEATURES, C.PI_LOWER).fit(X, y),
              "upper": make(backend, best, P.PHASE_FEATURES, C.PI_UPPER).fit(X, y),
              "cqr_offset_log10": cqr, "pi_coverage_raw": cov_raw, "log_eps": P.LOG_EPS,
              "metals_trained": sorted(metals.unique()),
              "ranges": {f: (float(X[f].min()), float(X[f].max())) for f in P.PHASE_FEATURES if X[f].notna().any()},
              "trained_on": "Phase 1: Jaffari et al. (Sr, Ba, Co) + Mendeley Pb/Cd (Yue 2024)",
              "is_demo": False}
    C.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, C.MODELS / "phase1_model.pkl")

    # ---- permutation importance (log scale) -------------------------------------------------
    base_pred = L(final.predict(X))
    imp = {}
    rng = np.random.default_rng(1)
    for f in P.PHASE_FEATURES:
        if X[f].nunique(dropna=True) <= 1:
            continue
        d = []
        for _ in range(5):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].to_numpy())
            d.append(np.mean(np.abs(L(final.predict(Xp)) - base_pred)))
        imp[f] = np.mean(d)
    imp = pd.Series(imp).sort_values()

    # ---- save tables -----------------------------------------------------------------------
    A.to_csv(OUT / "A_leave_biochar_out.csv", index=False)
    B.to_csv(OUT / "B_leave_one_metal_out.csv", index=False)
    Cc.to_csv(OUT / "C_leave_one_source_out.csv", index=False)
    imp.to_csv(OUT / "permutation_importance.csv", header=["mean_abs_change_log10"])

    # ---- figures ---------------------------------------------------------------------------
    mlist = sorted(metals.unique())
    col = {m: SERIES[i] for i, m in enumerate(mlist)}
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for m in mlist:
        k = (metals == m).to_numpy()
        ax.scatter(y[k], pA[k], s=12, alpha=0.6, color=col[m], edgecolor="#fcfcfb", linewidth=0.4, label=m)
    lim = [max(1e-5, np.nanmin([y.min(), np.nanmin(pA)]) / 2), max(y.max(), np.nanmax(pA)) * 2]
    ax.plot(lim, lim, ls="--", color=INK2, lw=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("Measured uptake (mmol/g)"); ax.set_ylabel("Predicted uptake (mmol/g)")
    ax.set_title(f"Leave-biochar-out CV  (R² log = {A.loc[0, 'R2_log']:.2f})", loc="left")
    ax.legend(frameon=False, title="metal", loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig_A_parity_leave_biochar_out.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    models = ["with ion descriptors", "without ion descriptors", "naive baseline (median)"]
    w = 0.26
    for i, mdl in enumerate(models):
        sub = B[B["model"] == mdl].set_index("held_out_metal").reindex(mlist)
        ax.bar(np.arange(len(mlist)) + (i - 1) * w, sub["median_factor_error"], width=w - 0.03,
               color=SERIES[i], label=mdl)
    ax.axhline(1, color=INK2, lw=1)
    ax.set_xticks(np.arange(len(mlist)), mlist)
    ax.set_yscale("log")
    ax.set_ylabel("Typical prediction error\n(factor, 1 = perfect)")
    ax.set_xlabel("Metal held out of training")
    ax.set_title("Leave-one-metal-out: can the model predict a metal it has never seen?", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_B_leave_one_metal_out.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(imp) + 1.2))
    ax.barh(imp.index, imp.values, color=SERIES[0], height=0.6)
    ax.set_xlabel("Mean |change in log10 uptake| when shuffled")
    ax.set_title("Phase 1 permutation importance", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_importance.png"); plt.close(fig)

    pdp_feats = [f for f in ["ph", "c0_mmol_L", "dose_g_L", "contact_time_min", "pyrolysis_temp_C",
                             "sbet_m2_g", "o_c_atomic", "h_c_atomic"] if X[f].notna().sum() > 20]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.2))
    for ax, f in zip(axes.flat, pdp_feats):
        for m in mlist:
            Xm = X[(metals == m).to_numpy()]
            if Xm[f].nunique() < 3:
                continue
            grid = np.linspace(*Xm[f].quantile([0.05, 0.95]), 20)
            curve = []
            for v in grid:
                Xg = Xm.copy(); Xg[f] = v
                curve.append(np.median(final.predict(Xg)))
            ax.plot(grid, curve, color=col[m], label=m)
        ax.set_yscale("log"); ax.set_xlabel(f); ax.set_ylabel("median predicted uptake (mmol/g)")
        if f in ("c0_mmol_L", "contact_time_min", "sbet_m2_g", "dose_g_L"):
            ax.set_xscale("log")
    for ax in list(axes.flat)[len(pdp_feats):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8, title="metal")
    fig.suptitle("Phase 1 partial dependence, per metal (each curve averaged over that metal's own rows)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT / "fig_pdp_per_metal.png"); plt.close(fig)

    # ---- report ------------------------------------------------------------------------------
    fmt = lambda t: t.round(3).to_markdown(index=False)  # noqa: E731
    gain = B.pivot(index="held_out_metal", columns="model", values="median_factor_error")
    rel = gain["with ion descriptors"] / gain["without ion descriptors"]
    better = int((rel < 0.95).sum())          # at least 5 % smaller error counts as a real improvement
    worse = int((rel > 1.05).sum())
    beat_base = int((gain["with ion descriptors"] < 0.95 * gain["naive baseline (median)"]).sum())
    srcA = Cc.iloc[0]
    lab_proxy = [f for f in imp.index[::-1][:4] if f in ("pyrolysis_time_min", "ads_temp_C")]
    rep = ["# Phase 1 report - general metal-biochar model", "",
           f"Backend: {backend}. Data: {len(df)} rows, {groups.nunique()} biochars, metals {', '.join(mlist)}. "
           "All scores on log10(uptake, mmol/g).", "",
           "## A. Leave-biochar-out (new biochar, known metal)", fmt(A), "",
           "## B. Leave-one-metal-out (new metal)", fmt(B), "",
           f"Ion descriptors gave a real improvement (>= 5 % smaller error) for {better} of {len(mlist)} held-out "
           f"metals and made {worse} worse; the rest were unchanged. The model beat the naive baseline for "
           f"{beat_base} of {len(mlist)}. With only {len(mlist)} metals, all divalent, the descriptors have too "
           "little variation to learn from - this test becomes meaningful once rare earths (3+) are added.", "",
           "Note: Ba and Co were measured on the same two biochars as part of the Sr data, so for them this test "
           "is 'new metal on a known biochar' and looks easier than it is. Pb and Cd (new metal AND new biochars) "
           "are the realistic cases.", "",
           "## C. Leave-one-source-out (new lab)", fmt(Cc), "",
           "Each source alone does not predict the other well: Phase 1 data alone is not enough to set absolute "
           "uptake levels for a new lab/metal. A positive Spearman means part of the TREND carries over.", "",
           "## Permutation importance", imp.round(4).to_frame("mean |change log10|").to_markdown(), "",
           ("Caution: " + ", ".join(lab_proxy) + " rank highly but differ systematically between the two labs, so "
            "the model may partly be using them to recognise WHICH LAB a row comes from rather than for "
            "chemistry. Treat their importance with suspicion until more sources are added.") if lab_proxy else "",
           "",
           f"## 95 % prediction interval\nRaw quantile coverage (leave-biochar-out): {cov_raw:.0%}; "
           f"conformal offset {cqr:.3f} log10 units applied in the saved model.", "",
           "## How to read this",
           "- R2_log near 1 and a median factor error near 1 are good. A factor error of 2 means a typical "
           "prediction is within 2x of the measured value.",
           "- Spearman = whether the model ranks conditions correctly even if the absolute level is off. "
           "For transfer to rare earths, a correct ranking (trends) matters most; Phase 2 corrects the level.",
           "- Phase 1 contains only DIVALENT cations (Fe3+ rows had to be excluded), so the ion_charge "
           "descriptor is constant here and cannot learn the 2+ vs 3+ difference yet.",
           "- In test C the two sources share no metals, so it combines 'new lab' and 'new metal'."]
    (OUT / "phase1_report.md").write_text("\n".join(rep))
    (OUT / "phase1_summary.json").write_text(json.dumps(
        {"backend": backend, "params": best, "A": A.to_dict("records"), "B": B.to_dict("records"),
         "C": Cc.to_dict("records")}, indent=2, default=float))
    print("\n".join(rep[:12]))
    print(f"\nSaved outputs/phase1/ and outputs/models/phase1_model.pkl")


if __name__ == "__main__":
    main()
