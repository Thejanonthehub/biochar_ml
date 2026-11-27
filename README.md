# Predicting Nd/Pr adsorption on HNO₃-activated water hyacinth biochar with machine learning

**Goal:** predict how much neodymium (Nd) and praseodymium (Pr) a biochar made from water hyacinth
(an invasive aquatic weed) can adsorb, from how the biochar was made and the conditions of the test.
A model like this can point the lab towards the most promising biochar recipes before they are made,
supporting low-cost recovery of rare earths (e.g. from magnet-recycling solutions).

**Status (27 Nov 2026):** Phases 1 and 2 are built and tested with open data. Phase 3, our own Nd/Pr
measurements, has not started yet, so **the model cannot yet be trusted for Nd/Pr on biochar**.
Progress is recorded in [RESEARCH_LOG.md](RESEARCH_LOG.md).

---

## The problem: no data for exactly this system

No public dataset contains rare earths adsorbed on HNO₃-activated water hyacinth biochar. Instead of
waiting for one, the model is trained in **phases**, each adding knowledge that is closer to the target.

```mermaid
flowchart LR
    P1["<b>Phase 1</b><br/>General metals on biochar<br/>Sr, Ba, Co, Pb, Cd<br/><i>1,636 measurements</i>"]
    P2["<b>Phase 2</b><br/>Bridging data<br/>Nd, Dy, Yb on kaolinite<br/>+ U on acid-treated biochar<br/><i>728 measurements</i>"]
    P3["<b>Phase 3</b><br/>Our target system<br/>Nd, Pr on HNO₃-activated<br/>water hyacinth biochar<br/><i>to be measured</i>"]
    M["<b>Model</b><br/>CatBoost<br/>+ 95% interval<br/>+ explanations"]
    P1 -->|"how pH, dose, C₀, char<br/>properties affect uptake"| P2
    P2 -->|"rare-earth chemistry,<br/>effect of acid treatment"| P3
    P3 --> M
```

Each phase is **kept only if it measurably helps** the next one (at least 5 % smaller prediction error
on materials the model has never seen). This guards against "negative transfer", where unrelated data
makes predictions worse.

![Training data used so far](biochar_ndpr_ml/docs/figures/data_overview.png)

## What the model takes in

| Group | Inputs |
|---|---|
| How the biochar was made | pyrolysis temperature and time, acid concentration (HNO₃), activation time and temperature, acid-to-char ratio |
| What the biochar is like | BET surface area, atomic O/C and H/C (from C, H, O wt%), point of zero charge (pHpzc) |
| Test conditions | initial concentration C₀, pH, adsorbent dose, contact time, temperature, background salt, other rare earths present |
| The metal ion | charge, ionic radius, electronegativity, hydrolysis constant |

The output is the adsorption capacity **qe** (mmol/g, also reported in mg/g), with a 95 % prediction interval.

## How the model is tested

A model that has seen measurements from a biochar will predict that same biochar well, but that does
not show it can handle a **new** biochar. So every test here hides whole materials (or whole metals)
during training and predicts them afterwards. The headline number is the **typical error factor**: 1.4×
means a typical prediction is within about 40 % of the measured value.

## Results so far

![Results at a glance](biochar_ndpr_ml/docs/figures/results_at_a_glance.png)

*(CatBoost run, 26 Nov 2026)*

| Test | Without the extra phase | With it |
|---|---|---|
| Predict a **new biochar** for a metal already seen (Phase 1) | - | R² 0.77, error 1.46× |
| Predict **Nd** never seen in training (on kaolinite) | Phase 1 only: 4.5× | Phase 1 + 2: 1.2–1.5× |
| Predict a **new acid-treated biochar** (uranium) | Sun data only: 1.47× | + Phase 1: 1.38× (R² 0.81 → 0.85) |

What this means:

1. **Phase 1 helps.** Knowledge from ordinary metals on biochar improved predictions for a new
   acid-treated biochar by 6 %.
2. **Rare-earth data is essential.** Without Phase 2 the model is off by about 4.5× for rare earths. With it,
   1.2–1.5×.
3. **Ion properties are not yet reliable.** For Nd they made predictions worse with CatBoost (1.49× vs 1.20×
   without). This will be decided on our own data in Phase 3.
4. **The honest limit:** every rare earth in the training data is on a mineral, and every biochar in the
   training data has a non-rare-earth metal. The model cannot yet separate "rare-earth effects" from "mineral
   effects". Only Phase 3 can fix this.

<details>
<summary><b>More figures</b> (click to open)</summary>

**Phase 1: predicted vs measured uptake for biochars hidden from training**
![Phase 1 parity](biochar_ndpr_ml/docs/figures/phase1_parity_new_biochar.png)

**Phase 1: what the model learned (effect of each input, per metal)**
![Phase 1 trends](biochar_ndpr_ml/docs/figures/phase1_trends_per_metal.png)

**Phase 2: uptake vs pH for each rare earth, predicted without ever seeing that rare earth**
![pH edges](biochar_ndpr_ml/docs/figures/phase2_pH_edges_hidden_REE.png)

**Phase 2: transfer checks**
![Transfer checks](biochar_ndpr_ml/docs/figures/phase2_transfer_checks.png)

**Phase 2: preview for Nd/Pr on an acid-treated biochar. NOT validated, shown only to illustrate the gap**
![Preview](biochar_ndpr_ml/docs/figures/phase2_preview_NdPr_NOT_validated.png)
</details>

## Data sources

| Phase | Dataset | What it adds | Licence |
|---|---|---|---|
| 1 | Jaffari et al., heavy metal ions on biochar (GitHub `ZeeshanHJ/Transformer_models_prediction`) | Sr, Ba, Co uptake on 9 biochars | not stated - check before reuse |
| 1 | Mendeley Data doi:[10.17632/ftwh7wzzy8.1](https://doi.org/10.17632/ftwh7wzzy8.1) | Pb, Cd uptake on 29 biochars | see dataset page |
| 2 | Ramazanova et al. 2025, WashU doi:[10.7936/6rxs-108281](https://doi.org/10.7936/6rxs-108281); article doi:[10.1021/acsearthspacechem.4c00389](https://doi.org/10.1021/acsearthspacechem.4c00389) | Nd, Dy, Yb on kaolinite vs pH, salt, concentration | CC BY 4.0 |
| 2 | Sun et al., U(VI) on acid-modified biochar (GitHub `stephanieee528/Biochar_Adsorption_Predictor`) | acid-treatment effects on biochar | not stated - check before reuse |
| 3 | Own experiments, University of Kelaniya | Nd, Pr on HNO₃-activated water hyacinth biochar | not public |

Every row removed during cleaning is listed with its reason in `data/processed/phase*_excluded_rows.csv`.

## Run it yourself

Requires Python 3.11+.

```bash
pip install -r requirements.txt
python scripts/10_phase1_build.py     # Phase 1 dataset
python scripts/11_phase1_train.py     # Phase 1 model + tests   -> outputs/phase1/
python scripts/12_phase2_build.py     # Phase 2 dataset
python scripts/13_phase2_train.py     # Phase 2 model + tests   -> outputs/phase2/
python scripts/20_readme_figures.py   # refresh the figures in this README
```

CatBoost is used when installed; otherwise scikit-learn's HistGradientBoosting is used automatically.
Trained model files (`.pkl`) are not stored in the repository; the scripts recreate them.

## Repository layout

```
src/bcml/         shared code: feature schema, data converters (phases.py), model wrapper, plots
scripts/10-13     phased pipeline (current)
scripts/20        README figures
scripts/01-04     early prototype, kept for reference (docs/LEGACY_PROTOTYPE.md)
data/raw/         original datasets, unchanged
data/reference/   ion properties (radius, electronegativity, hydrolysis constants)
data/processed/   cleaned datasets + excluded-row lists
data/lab/         template for our own measurements (real lab data is NOT pushed)
outputs/          reports, tables and figures from each phase
docs/             project notes, figures, legacy guide
RESEARCH_LOG.md   dated record of what was done and decided
```

## Methods in brief

- **Model:** gradient-boosted trees (CatBoost) on log₁₀(qe), with each data source given equal weight.
- **Validation:** grouped cross-validation (whole biochars, metals or rare earths held out).
- **Uncertainty:** 95 % prediction intervals by conformalised quantile regression.
- **Explanations:** permutation importance and partial-dependence plots; SHAP planned for Phase 3.
- **Data harmonisation:** molar units, atomic O/C and H/C recomputed from wt%, rows above hydroxide
  precipitation pH removed, mass-balance checks.

Details, caveats and open questions are in [biochar_ndpr_ml/docs/PROJECT_NOTES.md](docs/PROJECT_NOTES.md).

