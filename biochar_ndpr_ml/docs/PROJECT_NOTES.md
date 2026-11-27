# Project notes: decisions, caveats, results, next steps

*Started 24 Nov 2026. Keep this file updated as the project evolves.*

## 1. Data sources

| Dataset | Status | Used? | Why |
|---|---|---|---|
| **Sun et al.**: U(VI) on acid-modified biochar, 589 rows, 26 biochars, 18 papers. GitHub `stephanieee528/Biochar_Adsorption_Predictor` (commit 6504cef, Dec 2025) | in `data/raw/` | **Yes, the base model** | Metal (actinide) adsorption on acid-treated chars. Same 15 features as the GUI in the plan (slide 13 is this repo's GUI). |
| **Jaffari et al. 2023** (UNIST): 3,757 rows, organic emerging contaminants. GitHub `ZeeshanHJ/Adsorption-capacity-prediction-for-ECs` | in `data/raw/` | No (reference only) | 14 organic pollutants (pharmaceuticals, herbicides): π–π/hydrophobic uptake, not metal complexation. No acid-modification or pHpzc fields. Merging would add mostly-empty columns and the wrong chemistry. |
| **BiocharDS V1.0** (Gao et al., Figshare, 2,438 rows) | **manual download needed** | not yet | Figshare is not reachable from the build environment. Download it and put it in `data/raw/manual_downloads/`. |
| **Zhu, Wang & Ok 2019**, J. Hazard. Mater. 378, 120727 (353 experiments, 44 biochars, Pb/Cd/Ni/As/Cu/Zn). The "Yaseen & Alhalimi 353 experiments" set appears to be this dataset reused; cite Zhu et al. | manual (supplementary file) | not yet | Analogue metals for the REE descriptors. Target is often removal efficiency (%); needs C₀ and dose to convert to qe. |
| **Abu-Shareha et al.** (Cd, 1,150 rows) | manual | not yet | Cd only, so it adds metal diversity. Check its feature overlap first. |

Citations: get the full reference for Sun et al. from the paper itself. The repo does not
give one. It is the LLM-assisted literature-mining study reporting CatBoost test R² = 0.98.
Jaffari et al. 2023 is listed in their README. Verify the journal details before citing.

## 2. Things you must check (affect correctness)

1. **Sun `Acid_Type` codes (1–6) are undocumented.** `data/reference/sun_acid_type_mapping.csv`
   holds my inference from sample names. **Code 5 = HNO₃** (oxidised chars at 4.5–8 mol/L,
   70–90 °C) and **code 4 = H₃PO₄** (`*-PO4` samples). Codes 1, 2, 3, 6 are left as
   `sun_code_N`. Confirm them in the Sun et al. SI. If 5 is not HNO₃, your lab `HNO3` rows
   become a category the base model has never seen.
2. **`Seq_P_M`** is read as 1 = acid treatment after pyrolysis, 0 = before (impregnation). This
   is consistent with the sample names but should also be confirmed.
3. **O/C in Sun's data is a mass ratio** (O wt% ÷ C wt%, median ratio 1.00 vs. their column),
   not the atomic O/C usual in van Krevelen plots. Enter yours the same way. The template
   computes it for you.
4. **Metal descriptors** in `data/reference/metal_descriptors.csv` (ionic radius,
   electronegativity, hydrolysis log K₁) are approximate literature values marked
   "verify". Check them against Shannon (1976) and Baes & Mesmer (1976) before publishing.
   Uranyl (linear UO₂²⁺) is only crudely described by single-ion descriptors.
5. Data-quality flags in the Sun set (full list in `outputs/metrics/data_quality.txt`):
   - BDC/MoS₂-PO₄ has C = 1.2 wt% and O/C = 2.0, a composite and an outlier.
   - MSR_ox and KES_ox have identical C/O (imputed: the file is "MICE"-imputed).
   - Heating rate is 0 in 44 % of rows (probably "not reported").
   - 14 rows have identical inputs.
   `EXCLUDE_COMPOSITES` in `src/bcml/config.py` lets you drop the two composites.

## 3. Results so far (literature base model, scikit-learn backend)

| Model | Random 80/20 test R² | Random 5-fold R² | **Leave-biochar-out 5-fold R²** |
|---|---|---|---|
| HistGB, tuned (CatBoost stand-in) | 0.97 | 0.96 | **0.76** |
| Gradient Boosting | 0.98 | 0.98 | 0.74 |
| Random Forest | 0.97 | 0.96 | 0.68 |
| Extra Trees | 0.98 | 0.97 | 0.66 |
| AdaBoost | 0.63 | 0.69 | 0.45 |

Best hyperparameters (grouped CV): depth 4, learning rate 0.05, l2 8.5, 656 iterations.
These are shallow, strongly regularised trees, which is what you would expect with only
26 distinct materials.

**Key point for the paper:** with a random split, rows from the same biochar (same
synthesis, different pH/C₀) land in both train and test. That gives R² ≈ 0.97, the figure
papers report. When whole biochars are held out, which is the real use case (predicting a
char you have not made), R² drops to about 0.76. Model rankings also change: Extra Trees
looks best on a random split and is among the worst on new biochars. Report both, and use
grouped validation for decisions.

**Prediction interval:** the raw 2.5–97.5 % quantile models covered only 61 % of
held-out values (base) and 68 % (demo fine-tune). Both are now corrected by conformalised
quantile regression (Romano et al. 2019), which widens the interval using held-out errors.
The demo fine-tune reaches 95 % coverage. That 95 % is checked on the same held-out rows
used to set the correction, so it is slightly optimistic.

**What the literature model learned (uranium, not Nd/Pr):**
- C₀ ≫ dose > pH > surface area > pHpzc ≈ pyrolysis T > acid conc.
- pH: optimum around 4.5–6.5, falling above about 8.
- Pyrolysis T: rises to about 450 °C, then plateaus. There is **no** peak-then-decline.
- O/C: almost flat.
So the mechanisms on slides 9–11 (HNO₃ concentration as 2nd driver, a 540 °C optimum,
"over-carbonisation" giving negative SHAP) are **not** shown by this data. Those slides
are illustrations from the planning document, not results. Do not cite them. Test them
on your own lab model.

## 4. Fine-tuning (slide 6): how it is evaluated

`03_finetune.py` holds out whole lab biochars and compares:
- `literature_only` (the base model alone)
- `lab_only` (the "traditional approach", slide 3)
- literature + lab with lab weight w ∈ {1, 2, 5, 10, 20, 50}
- `warmstart` (CatBoost only)

It keeps whichever predicts held-out lab biochars best. That comparison is your evidence
that transfer learning helps. If `lab_only` wins with real data, say so; it is a legitimate
result. The demo run picked w = 5, but the demo numbers are synthetic and mean nothing.

## 5. Not tested in the build environment

Package installation was blocked where this was built, so these paths are written to
the standard APIs but have **not yet been run**:
- the CatBoost backend, including the `warmstart` strategy
- the SHAP beeswarm
- the real Streamlit UI (the app logic was run through a stand-in)

On your first run with `pip install -r requirements.txt`, watch for errors in those
steps and send me the message if anything fails.

## 6. Suggested next steps

1. Confirm the Acid_Type / Seq_P_M coding from the Sun et al. SI.
2. Enter existing Nd/Pr batch data into the template (≥ 3 biochars; aim for 50–100 rows
   across pH 2–6 and a C₀ range).
3. Add a multi-metal heavy-metal dataset (Yaseen or Abu-Shareha) so the metal descriptors
   carry information. Right now the model sees only U and Nd/Pr.
4. Consider adding lanthanide-on-biochar literature points (La, Nd, Ce studies exist).
   Even 50–100 such rows would be a far closer source domain than uranium.
5. Use the GUI / PDPs to choose the next synthesis conditions, then validate them in the lab.

## 7. Update 25 Nov 2026: change of data strategy

- **Status, stated plainly:** the base model is a real model, but of *uranium* (Sun et al.). The
  Nd/Pr model (`ndpr_model_DEMO`) was trained on invented numbers to test the code and is
  meaningless. No part of the pipeline predicts Nd/Pr yet.
- **Decision:** move away from the Sun dataset as the base (undocumented Acid_Type/Seq_P_M codes,
  imputed values, uranium not lanthanides). Keep it only as an optional comparison.
- **Literature reality (OpenAlex, 25 Nov 2026):** only about 5 papers match biochar + neodymium +
  adsorption; about 139 match (biochar OR hydrochar) + (Nd OR La) + adsorption; about 146 match water
  hyacinth + biochar + adsorption. No paper on Nd/Pr on water hyacinth biochar or on HNO₃-modified
  biochar with REEs was found.
- **New data plan:** (1) own DoE lab data as the core (8–12 chars across pyrolysis T, HNO₃ conc.
  incl. 0 M, activation time; mixed Nd+Pr solutions; BET, CHNO, pHpzc on every char);
  (2) literature analogues mined with the new pipeline: group A REE-on-carbon, group B water
  hyacinth char (any metal), group C HNO₃-modified char (any metal); (3) raw data requested from
  authors.
- **New tool: `literature_mining/`** (separate zip). Search (OpenAlex) → screening → PDFs →
  AI extraction with verbatim evidence + 2 passes → WebPlotDigitizer queue → unit conversion +
  QC in code → human review → spot-check error rate. Every row carries ref_id, citation, DOI
  and table/figure location. Feature schema = the user's feature list (`schema/fields.csv`),
  plus qe / Ce / removal % as targets and H wt% for H/C. O/C and H/C stored as ATOMIC ratios.
  The test suite (30 checks) passes. Not yet run live: OpenAlex download, PDF download, Anthropic API.
- **Next:** run steps 1–2, then a 5-paper extraction pilot; measure the error rate before scaling.
  The ML model's features then need updating to the new schema (pyrolysis time in min, activation
  S/L ratio, contact time, atomic O/C and H/C, temperature in °C).

## 8. Phase 1 results (26 Nov 2026, scikit-learn backend)

- Data: 1,636 rows, 38 biochars, metals Sr, Ba, Co (Jaffari et al., UNIST) + Pb, Cd (Mendeley, Yue 2024).
  598 rows excluded with logged reasons: anions; background salt/DOM; pH above hydroxide precipitation
  (this removed ALL Fe(III) rows, which were at pH 7); Mendeley summary/blank rows; 15 Cd rows where
  Ce and removal % disagree; 17 Cd rows with computed qe > 2x that biochar's max reported qe.
- Jaffari's H/C and O/C columns are mass ratios; atomic ratios are recomputed from wt% for all sources.
- A (leave-biochar-out): R2_log 0.76, typical error factor 1.43 (Cd 0.83, Sr 0.78, Pb 0.72; Ba/Co
  weak, only 2 biochars each).
- B (leave-one-metal-out): beats the naive baseline for all 5 metals, but ion descriptors made no real
  difference (all within 5 %). Expected: 5 divalent metals give the descriptors nothing to learn from.
  The test becomes meaningful with Nd3+/Pr3+ in Phase 2.
- C (leave-one-source-out): poor (R2_log < 0, factor error about 2.2-2.4; Spearman 0.66 / 0.32).
  One lab's data alone does not set absolute levels for another lab and metal; trends partly carry over.
- Learned trends are chemically sensible (pH rise to about 4.5 then plateau, C0 up, per-gram uptake
  down with dose, time plateau after 2-3 h, Pb/Cd up with pyrolysis T).
- Caution: pyrolysis time ranks 3rd in importance but differs between the two labs, so it may be acting
  as a lab identifier.
- Implication for Phase 2: expect Phase 1 to help with TRENDS, not absolute REE uptake levels. Keep
  Phase 1 only if it improves leave-biochar-out predictions on REE data compared with an REE-only model.

## 9. Update 26 Nov 2026: literature mining dropped

- The user decided not to pursue literature mining (the `literature_mining/` folder was removed).
- The plan is now two phases: Phase 1 (analogue metals, done) -> Phase 2 (own Nd/Pr data on HNO3-activated
  water hyacinth biochar). The ion descriptor table now lives in `data/reference/ree_descriptors.csv`.
- Phase 1 on the user's Mac with CatBoost: leave-biochar-out R2_log 0.77 (Cd 0.91, Sr 0.79, Pb 0.69;
  Ba, Co weak). Leave-one-metal-out: Cd held out was worse than the naive baseline (factor 3.6 vs 2.9);
  descriptors helped Pb, hurt Ba. Same conclusion as before: trends transfer, absolute levels do not.
- Consequence: no rare-earth data exists in the model until the user's own experiments. The keep-or-drop
  check for Phase 1 will be run on the user's Nd/Pr data (leave-biochar-out), so their experiments need
  several distinct biochars (aim 8-12).

## 10. Update 26 Nov 2026: new Phase 2 from open data (replaces literature mining)

- **Plan is now three phases:** Phase 1 (analogue metals on biochar) -> **Phase 2 (open bridging data)** ->
  Phase 3 (own Nd/Pr data on HNO3-activated water hyacinth biochar).
- **Phase 2 data** (`scripts/12_phase2_build.py`, 728 rows):
  - WashU kaolinite KGa-2, Nd/Dy/Yb (Ramazanova et al. 2025, doi:10.7936/6rxs-108281, CC BY 4.0; article
    doi:10.1021/acsearthspacechem.4c00389): 219 rows kept. qe = % adsorbed x total REE / 0.2 g/L (agrees
    with the authors' Kd, median ratio 1.0). Kept: NaCl series (1-100 mM, as `ionic_strength_M`), isotherms,
    mixed Nd+Dy+Yb batches (`co_ree_mmol_L`). Dropped: citrate, oxalate, CaCl2, CO2-free, authors'
    precipitation flag, % adsorbed below its uncertainty. Assumed: 22 C (readme says room temperature);
    KGa-2 BET 23.5 m2/g (Clay Minerals Society).
  - Sun et al. U(VI) on acid-modified biochar: 509 rows, 24 chars (composites removed). Acid type codes are
    undocumented, so only acid concentration is used (`acid_conc_M`). O/C recomputed atomic from wt%.
  - WashU goethite (doi:10.7936/6rxs-103702) not supplied yet; slot `data/raw/analogue/washu_goethite_2024/`.
- **Schema changes (all phases):** `hno3_conc_M` renamed `acid_conc_M`; new `adsorbent_is_mineral`,
  `ionic_strength_M`, `co_ree_mmol_L`, `hydrolysis_logK1` (REEs: Klungness & Byrne 2000; divalent metals and
  U: Baes & Mesmer 1976, verify). Yb added to `ree_descriptors.csv`. Phase 1 must be rebuilt (scripts 10, 11).
- **Phase 2 results (sklearn backend, Phase 1 hyperparameters, equal weight per source):**
  - A, leave-one-REE-out on kaolinite: Nd hidden -> error factor 1.19 (R2_log 0.90); Dy 1.20; Yb 1.15.
    Naive 2.1-2.2; Phase 1 model alone ~16 (it has never seen a 3+ ion or a mineral). Ion descriptors made
    no real difference (the 3 REEs behave alike on kaolinite).
  - B, new Sun acid-modified char: Sun only 1.43, + Phase 1 1.45, + kaolinite 1.45 (R2_log 0.81 -> 0.83):
    no real difference.
  - C, Phase 1 forgetting check: 1.44 -> 1.49 (+3 %): no real harm.
  - Conformal 95 % interval offset 0.35 log10 units (raw coverage 71 %).
- **Honest limit:** every 3+ ion in training is on a mineral and every biochar row has a 2+ ion, so
  "trivalent" and "mineral" are confounded. The Nd/Pr-on-biochar preview figure is an untested extrapolation.
- **Keep-or-drop (Phase 3):** fine-tune from the Phase 1 model and from the Phase 2 model; score both by
  leave-biochar-out on the user's own biochars; keep Phase 2 only if >= 5 % better.
