"""Phase 2, step 2 - train the bridging model (Phase 1 + Phase 2 data pooled) and test what it adds.

Run:  python scripts/13_phase2_train.py [--backend auto|catboost|sklearn] [--n-iter 0]

Needs data/processed/phase1_dataset.csv (scripts/10) and phase2_dataset.csv (scripts/12).
Training uses all sources together, each source given the same total weight.
Hyperparameters are taken from Phase 1 (outputs/phase1/phase1_summary.json) unless --n-iter > 0.

Three honest tests (all on log10 uptake in mmol/g):
  A. leave-one-REE-out on kaolinite   hide Nd (then Dy, then Yb) completely and predict it.
       Does the model use the ion descriptors to tell rare earths apart, or just copy the other two?
  B. leave-biochar-out on acid-modified biochars (Sun)   does Phase 1 knowledge help predict a NEW
       acid-treated biochar, and does adding the kaolinite REE data harm it?
  C. leave-biochar-out on Phase 1 biochars   does adding Phase 2 make the old predictions worse?
Writes outputs/phase2/ (report, tables, figures) and outputs/models/phase2_model.pkl
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bcml import config as C  # noqa: E402
from bcml import phases as P  # noqa: E402
from bcml.models import BCModel, resolve_backend, sample_params  # noqa: E402
from bcml.plots import INK2, SERIES, plt  # noqa: E402

OUT = C.OUT / "phase2"
warnings.filterwarnings("ignore", message="An input array is constant")
F = P.PHASE_FEATURES
NO_ION = [f for f in F if f not in P.ION_FEATURES]
DEFAULT_PARAMS = {"learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3.0, "iterations": 800}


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


def make(backend, params, features, quantile=None):
    return BCModel(backend=backend, features=features, cat_features=[], log_eps=P.LOG_EPS,
                   quantile=quantile, **params)


def fit(backend, params, train, features=F, quantile=None):
    """Train on a data frame; every source gets the same total weight."""
    return make(backend, params, features, quantile).fit(train[features], train[P.TARGET].to_numpy(),
                                                         sample_weight=P.source_weights(train))


def grouped_oof(backend, params, data, splits, quantile=None):
    pred = np.full(len(data), np.nan)
    for tr, te in splits:
        pred[te] = fit(backend, params, data.iloc[tr], quantile=quantile).predict(data.iloc[te][F])
    return pred


def load():
    missing = []
    for path, script in ((P.PHASE1_CSV, "10_phase1_build.py"), (P.PHASE2_CSV, "12_phase2_build.py")):
        if not path.exists():
            missing.append(script)
    if missing:
        sys.exit("Run these first: " + ", ".join(f"python scripts/{s}" for s in missing))
    p1, p2 = pd.read_csv(P.PHASE1_CSV), pd.read_csv(P.PHASE2_CSV)
    if any(f not in p1 for f in F):
        sys.exit("phase1_dataset.csv is from an older version (feature list changed). "
                 "Run: python scripts/10_phase1_build.py  then run this script again.")
    p1["phase"], p2["phase"] = 1, 2
    return p1, p2, pd.concat([p1, p2], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--n-iter", type=int, default=0, help="0 = reuse the Phase 1 hyperparameters")
    args = ap.parse_args()
    backend = resolve_backend(args.backend)
    OUT.mkdir(parents=True, exist_ok=True)
    p1, p2, pool = load()
    kaol = p2[p2["source"] == "washu_kaolinite"].reset_index(drop=True)
    sun = p2[p2["source"] == "sun_U_acid_biochar"].reset_index(drop=True)
    print(f"Backend {backend} | Phase 1 {len(p1)} rows | Phase 2 {len(p2)} rows "
          f"(kaolinite {len(kaol)}, Sun {len(sun)}) | pooled {len(pool)}")

    # ---- hyperparameters ---------------------------------------------------------------------
    s1 = C.OUT / "phase1" / "phase1_summary.json"
    params = json.loads(s1.read_text())["params"] if s1.exists() else dict(DEFAULT_PARAMS)
    src = "Phase 1 search" if s1.exists() else "defaults"
    if args.n_iter > 0:
        gkf = list(GroupKFold(C.N_FOLDS).split(pool, groups=pool[P.GROUP]))
        rng, best_rmse = np.random.default_rng(C.RANDOM_SEED), np.inf
        for i in range(args.n_iter):
            prm = sample_params(rng)
            s = scores(pool[P.TARGET], grouped_oof(backend, prm, pool, gkf))
            print(f"  search {i + 1:>2}/{args.n_iter}  RMSE_log={s['RMSE_log']:.3f}")
            if s["RMSE_log"] < best_rmse:
                params, best_rmse, src = prm, s["RMSE_log"], "Phase 2 search"
    print("hyperparameters:", {k: round(v, 4) if isinstance(v, float) else v for k, v in params.items()}, f"({src})")

    # ---- A. leave-one-REE-out on kaolinite -----------------------------------------------------
    rows, edge_pred = [], {}
    rees = sorted(kaol["metal"].unique())
    for ree in rees:
        test = kaol[kaol["metal"] == ree]
        kaol_other = kaol[kaol["metal"] != ree]
        pool_other = pool[~((pool["source"] == "washu_kaolinite") & (pool["metal"] == ree))]
        y = test[P.TARGET].to_numpy()
        variants = {
            "Phase 1+2 pooled, with ion descriptors": fit(backend, params, pool_other).predict(test[F]),
            "Phase 1+2 pooled, no ion descriptors": fit(backend, params, pool_other, NO_ION).predict(test[F]),
            "kaolinite only (other 2 REEs)": fit(backend, params, kaol_other).predict(test[F]),
            "Phase 1 only (no Phase 2 data)": fit(backend, params, p1).predict(test[F]),
            "naive: median of other REEs": np.full(len(y), 10 ** np.median(L(kaol_other[P.TARGET]))),
        }
        edge_pred[ree] = variants["Phase 1+2 pooled, with ion descriptors"]
        for name, p in variants.items():
            rows.append({"held_out_REE": ree, "model": name, **scores(y, p)})
    A = pd.DataFrame(rows)

    # ---- B. leave-biochar-out on acid-modified biochars (Sun) ----------------------------------
    folds = list(GroupKFold(C.N_FOLDS).split(sun, groups=sun[P.GROUP]))
    preds = {k: np.full(len(sun), np.nan) for k in ("Sun only", "Sun + Phase 1", "Sun + Phase 1 + kaolinite REE")}
    for tr, te in folds:
        s_tr, s_te = sun.iloc[tr], sun.iloc[te][F]
        preds["Sun only"][te] = fit(backend, params, s_tr).predict(s_te)
        preds["Sun + Phase 1"][te] = fit(backend, params, pd.concat([s_tr, p1])).predict(s_te)
        preds["Sun + Phase 1 + kaolinite REE"][te] = fit(backend, params, pd.concat([s_tr, p1, kaol])).predict(s_te)
    B = pd.DataFrame([{"trained_on": k, **scores(sun[P.TARGET], v)} for k, v in preds.items()])

    # ---- C. leave-biochar-out on Phase 1 biochars (does Phase 2 harm what Phase 1 learned?) ----
    folds = list(GroupKFold(C.N_FOLDS).split(p1, groups=p1[P.GROUP]))
    preds = {k: np.full(len(p1), np.nan) for k in ("Phase 1 only", "Phase 1 + Phase 2")}
    for tr, te in folds:
        a_tr, a_te = p1.iloc[tr], p1.iloc[te][F]
        preds["Phase 1 only"][te] = fit(backend, params, a_tr).predict(a_te)
        preds["Phase 1 + Phase 2"][te] = fit(backend, params, pd.concat([a_tr, p2])).predict(a_te)
    Cc = pd.DataFrame([{"trained_on": k, **scores(p1[P.TARGET], v)} for k, v in preds.items()])

    # ---- final pooled model + conformal 95 % interval (leave-material-out residuals) -----------
    final = fit(backend, params, pool)
    gkf = list(GroupKFold(C.N_FOLDS).split(pool, groups=pool[P.GROUP]))
    y = pool[P.TARGET].to_numpy()
    lo = grouped_oof(backend, params, pool, gkf, C.PI_LOWER)
    hi = grouped_oof(backend, params, pool, gkf, C.PI_UPPER)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    E = np.maximum(L(lo) - L(y), L(y) - L(hi))
    cqr = float(np.quantile(E, min(1.0, (C.PI_UPPER - C.PI_LOWER) * (1 + 1 / len(E)))))
    cov_raw = float(np.mean((y >= lo) & (y <= hi)))
    bundle = {"kind": "phase2", "backend": backend, "params": params, "features": F, "median": final,
              "lower": fit(backend, params, pool, quantile=C.PI_LOWER),
              "upper": fit(backend, params, pool, quantile=C.PI_UPPER),
              "cqr_offset_log10": cqr, "pi_coverage_raw": cov_raw, "log_eps": P.LOG_EPS,
              "metals_trained": sorted(pool["metal"].unique()), "sources": sorted(pool["source"].unique()),
              "ranges": {f: (float(pool[f].min()), float(pool[f].max())) for f in F if pool[f].notna().any()},
              "trained_on": "Phase 1 (Jaffari Sr/Ba/Co, Mendeley Pb/Cd) + Phase 2 (WashU kaolinite Nd/Dy/Yb, "
                            "Sun U(VI) acid-modified biochar), equal weight per source",
              "is_demo": False}
    C.MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, C.MODELS / "phase2_model.pkl")

    # ---- permutation importance on the pooled data (log scale) ---------------------------------
    X = pool[F]
    base = L(final.predict(X))
    imp, rng = {}, np.random.default_rng(1)
    for f in F:
        if X[f].nunique(dropna=True) <= 1:
            continue
        d = []
        for _ in range(3):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].to_numpy())
            d.append(np.mean(np.abs(L(final.predict(Xp)) - base)))
        imp[f] = np.mean(d)
    imp = pd.Series(imp).sort_values()

    # ---- save tables ---------------------------------------------------------------------------
    A.to_csv(OUT / "A_leave_one_REE_out.csv", index=False)
    B.to_csv(OUT / "B_sun_leave_biochar_out.csv", index=False)
    Cc.to_csv(OUT / "C_phase1_forgetting_check.csv", index=False)
    imp.to_csv(OUT / "permutation_importance.csv", header=["mean_abs_change_log10"])

    # ---- figures -------------------------------------------------------------------------------
    models = list(A["model"].unique())
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w = 0.8 / len(models)
    for i, mdl in enumerate(models):
        sub = A[A["model"] == mdl].set_index("held_out_REE").reindex(rees)
        ax.bar(np.arange(len(rees)) + (i - (len(models) - 1) / 2) * w, sub["median_factor_error"],
               width=w * 0.9, color=SERIES[i], label=mdl)
    ax.axhline(1, color=INK2, lw=1)
    ax.set_xticks(np.arange(len(rees)), rees); ax.set_yscale("log")
    ax.set_xlabel("Rare earth hidden from training (kaolinite data)")
    ax.set_ylabel("Typical prediction error\n(factor, 1 = perfect)")
    ax.set_title("Test A - can the model predict a rare earth it has never seen?", loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_A_leave_one_REE_out.png"); plt.close(fig)

    # pH edges: measured vs leave-REE-out prediction, for the two main single-REE series
    series = [e for e in ("REE: 10 uM, NaCl: 10 mM", "REE: 1 uM, NaCl: 10 mM") if (kaol["experiment"] == e).any()]
    fig, axes = plt.subplots(1, len(rees), figsize=(4.2 * len(rees), 3.9), sharey=True)
    for ax, ree in zip(np.atleast_1d(axes), rees):
        k = (kaol["metal"] == ree).to_numpy()
        sub = kaol[k].assign(pred=edge_pred[ree])
        for j, e in enumerate(series):
            s = sub[sub["experiment"] == e].sort_values("ph")
            ax.scatter(s["ph"], s[P.TARGET], s=22, color=SERIES[j], edgecolor="#fcfcfb", linewidth=0.5,
                       label=f"measured, {e.split(',')[0][5:]}", zorder=3)
            ax.plot(s["ph"], s["pred"], color=SERIES[j], lw=1.6, ls="--", label=f"predicted, {e.split(',')[0][5:]}")
        ax.set_yscale("log"); ax.set_xlabel("pH"); ax.set_title(f"{ree} hidden from training", loc="left")
    np.atleast_1d(axes)[0].set_ylabel("Uptake on kaolinite (mmol/g)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Test A - pH edges in 10 mM NaCl: measured (dots) vs predicted without ever seeing that REE (dashed)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(OUT / "fig_A_pH_edges.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (tab, label, title) in zip(axes, ((B, "trained_on", "Test B - new acid-modified biochar (Sun, U)"),
                                              (Cc, "trained_on", "Test C - new Phase 1 biochar"))):
        ax.barh(tab[label], tab["median_factor_error"], color=SERIES[:len(tab)], height=0.55)
        for yy, v in enumerate(tab["median_factor_error"]):
            ax.text(v, yy, f"  {v:.2f}", va="center", fontsize=9)
        ax.set_xlabel("Typical prediction error (factor, 1 = perfect)")
        ax.set_title(title, loc="left"); ax.grid(axis="y", visible=False)
        ax.set_xlim(1, tab["median_factor_error"].max() * 1.2)
    fig.tight_layout(); fig.savefig(OUT / "fig_BC_transfer_checks.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 0.3 * len(imp) + 1.2))
    ax.barh(imp.index, imp.values, color=SERIES[0], height=0.6)
    ax.set_xlabel("Mean |change in log10 uptake| when shuffled")
    ax.set_title("Phase 2 permutation importance (pooled data)", loc="left"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "fig_importance.png"); plt.close(fig)

    # preview: what the model says NOW for Nd and Pr on an acid-treated biochar (NOT validated)
    ref = sun[F].median(numeric_only=True)
    ph = np.linspace(2, 7, 26)
    fig, ax = plt.subplots(figsize=(6.2, 4))
    desc = P.descriptors()
    for j, m in enumerate(("Nd", "Pr")):
        Xg = pd.DataFrame([ref] * len(ph))
        Xg["ph"] = ph
        Xg["c0_mmol_L"], Xg["dose_g_L"], Xg["contact_time_min"], Xg["ads_temp_C"] = 0.5, 1.0, 1440, 25.0
        Xg["ionic_strength_M"], Xg["co_ree_mmol_L"], Xg["adsorbent_is_mineral"] = np.nan, 0.0, 0.0
        for f in P.ION_FEATURES:
            Xg[f] = desc.loc[m, f]
        ax.plot(ph, final.predict(Xg[F]) * desc.loc[m, "molar_mass_g_mol"], color=SERIES[j], label=m)
    ax.set_xlabel("pH"); ax.set_ylabel("Predicted uptake (mg/g)")
    ax.set_title("Preview only - NOT validated: Nd/Pr on a typical acid-treated biochar", loc="left", fontsize=10)
    ax.legend(frameon=False)
    ax.text(0.01, -0.28, "Inputs: median Sun et al. biochar properties, C0 0.5 mmol/L (~72 mg/L), 1 g/L, 24 h, 25 C.\n"
            "No rare earth on biochar has been seen in training - only your Phase 3 data can confirm this.",
            transform=ax.transAxes, fontsize=7.5, color=INK2, va="top")
    fig.tight_layout(); fig.savefig(OUT / "fig_preview_NdPr_on_acid_biochar.png"); plt.close(fig)

    # ---- report (wording follows the numbers) --------------------------------------------------
    fmt = lambda t: t.round(3).to_markdown(index=False)  # noqa: E731
    fe = A.pivot(index="held_out_REE", columns="model", values="median_factor_error")
    full, noion = fe["Phase 1+2 pooled, with ion descriptors"], fe["Phase 1+2 pooled, no ion descriptors"]
    konly, p1only = fe["kaolinite only (other 2 REEs)"], fe["Phase 1 only (no Phase 2 data)"]
    naive = fe["naive: median of other REEs"]
    cnt = lambda a, b: (int((a < 0.95 * b).sum()), int((a > 1.05 * b).sum()))  # noqa: E731
    d_better, d_worse = cnt(full, noion)
    k_better, k_worse = cnt(full, konly)
    nd = "Nd" in fe.index
    Bf = B.set_index("trained_on")["median_factor_error"]
    Cf = Cc.set_index("trained_on")["median_factor_error"]
    rel = lambda a, b: f"{(a / b - 1) * 100:+.0f} %"  # noqa: E731

    def verdict(a, b, better, worse):
        return better if a < 0.95 * b else (worse if a > 1.05 * b else "no real difference")

    rep = ["# Phase 2 report - bridging model (Phase 1 + open rare-earth and acid-biochar data)", "",
           f"Backend: {backend}. Hyperparameters from {src}. Pooled data: {len(pool)} rows "
           f"({', '.join(f'{k} {v}' for k, v in pool['source'].value_counts().items())}); each source has the same "
           "total weight. All scores on log10(uptake, mmol/g).", "",
           "## A. Leave-one-REE-out on kaolinite (a rare earth the model has never seen)", fmt(A), "",
           f"- Ion descriptors (charge, radius, electronegativity, hydrolysis constant) gave a real improvement "
           f"(>= 5 % smaller error) for {d_better} of {len(rees)} hidden REEs and made {d_worse} worse.",
           f"- Compared with a model trained on the other two REEs on kaolinite only, the pooled model was better "
           f"for {k_better} and worse for {k_worse} of {len(rees)}.",
           (f"- For Nd (your target): pooled model error factor {full['Nd']:.2f}; kaolinite-only {konly['Nd']:.2f}; "
            f"Phase 1 alone {p1only['Nd']:.2f}; naive {naive['Nd']:.2f}.") if nd else "",
           f"- Phase 1 alone (no rare-earth data) was {'far ' if (p1only > 3 * full).all() else ''}worse than the "
           "pooled model on every hidden REE: the absolute level and pH position for 3+ ions only come from Phase 2.",
           "- Caution: with only 3 REEs on 1 mineral, 'leave one out' asks the model to extrapolate from 2 points. "
           "Nd is the largest of the three ions, so hiding Nd is the hardest case (true extrapolation).", "",
           "## B. New acid-modified biochar (Sun et al., U(VI), leave-biochar-out)", fmt(B), "",
           f"- Adding Phase 1 to the Sun data: {verdict(Bf['Sun + Phase 1'], Bf['Sun only'], 'helped', 'hurt')} "
           f"({rel(Bf['Sun + Phase 1'], Bf['Sun only'])} change in typical error; 5 % or more counts as real).",
           f"- Adding the kaolinite REE data on top: "
           f"{verdict(Bf['Sun + Phase 1 + kaolinite REE'], Bf['Sun + Phase 1'], 'helped', 'hurt')} "
           f"({rel(Bf['Sun + Phase 1 + kaolinite REE'], Bf['Sun + Phase 1'])} change in typical error; 5 % or more counts as real).", "",
           "## C. Does Phase 2 harm Phase 1? (leave-biochar-out on Phase 1 biochars)", fmt(Cc), "",
           f"- Effect of adding Phase 2 on the Phase 1 predictions: "
           f"{verdict(Cf['Phase 1 + Phase 2'], Cf['Phase 1 only'], 'improved', 'worsened')} "
           f"({rel(Cf['Phase 1 + Phase 2'], Cf['Phase 1 only'])} change in typical error; 5 % or more counts as real).", "",
           "## Permutation importance (pooled)", imp.round(4).to_frame("mean |change log10|").to_markdown(), "",
           "Caution: features filled for only ONE source (activation time/temperature and pHpzc: Sun only; ionic "
           "strength: kaolinite only) can act as a 'which dataset is this' label rather than as chemistry. "
           "High importance for them is not proof of a real effect.", "",
           f"## 95 % prediction interval\nRaw quantile coverage (leave-material-out): {cov_raw:.0%}; conformal "
           f"offset {cqr:.3f} log10 units applied in the saved model.", "",
           "## What this means",
           "- Phase 2 gives the model its first rare-earth (3+) data, so it now has a pH-edge shape and an "
           "uptake level for Nd-like ions, and acid-modified biochars teach it how acid concentration, O/C, pHpzc "
           "and surface area relate to uptake.",
           "- What Phase 2 CANNOT give: rare earths ON biochar. In the pooled data, every 3+ ion is on a mineral "
           "and every biochar row has a 2+ ion, so 'trivalent' and 'mineral' are mixed up. The model cannot yet "
           "separate them; fig_preview_NdPr_on_acid_biochar.png is an untested extrapolation.",
           "- Keep-or-drop decision (Phase 3): when your Nd/Pr data exists, fine-tune (a) from the Phase 1 model and "
           "(b) from this Phase 2 model, and score both by leave-biochar-out on YOUR biochars. Keep Phase 2 only "
           "if (b) is at least 5 % better.",
           "- Goethite data (doi:10.7936/6rxs-103702) would add a second mineral with Nd/Dy/Yb, which helps the "
           "model separate 'mineral type' from 'rare earth' effects."]
    (OUT / "phase2_report.md").write_text("\n".join(r for r in rep))
    (OUT / "phase2_summary.json").write_text(json.dumps(
        {"backend": backend, "params": params, "params_source": src, "A": A.to_dict("records"),
         "B": B.to_dict("records"), "C": Cc.to_dict("records"), "cqr_offset_log10": cqr}, indent=2, default=float))
    print("\n".join(rep[5:8] + rep[8:16]))
    print("\nSaved outputs/phase2/ and outputs/models/phase2_model.pkl")


if __name__ == "__main__":
    main()
