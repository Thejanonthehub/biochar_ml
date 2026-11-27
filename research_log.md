# Research log

A dated record of what was done, what was found and what was decided. Newest entries at the **bottom**.
Detailed numbers and caveats are in [docs/PROJECT_NOTES.md](docs/PROJECT_NOTES.md).

**How to add an entry:** copy the template at the end, fill it in, then commit and push
(the last cells of `github_setup.ipynb` do this for you).

---

## 2026-11-24 - Project start: first prototype

**Did**
- Started from the plan *End-to-End ML Pipeline Architecture for Biochar Adsorption Prediction*
  (literature pre-training with CatBoost, sample-weighted fine-tuning on lab data, SHAP/PDP, Streamlit GUI).
- Built a first pipeline on the Sun et al. dataset (U(VI) on acid-modified biochar, 589 rows, 26 biochars).
- Added a synthetic ("DUMMY") Nd/Pr file only to test that fine-tuning and the GUI run.

**Found**
- Random train/test split: R² ≈ 0.97. Holding out whole biochars: R² ≈ 0.76. Rows from the same biochar
  leak between train and test in a random split, so **grouped validation is used for all decisions**.
- Raw 95 % quantile intervals only covered 61–68 % of held-out values → added conformalised quantile regression.
- Sun et al. acid-type codes are undocumented, values are partly imputed (MICE), and the metal is uranium.

**Decided**
- The prototype is a working code base, not an Nd/Pr model. The synthetic Nd/Pr model means nothing.

---

## 2026-11-25 - Data strategy rethink and literature mining

**Did**
- Searched the literature (OpenAlex): about 5 papers on biochar + Nd + adsorption; none on Nd/Pr on water
  hyacinth biochar or on HNO₃-modified biochar.
- Built a literature-mining pipeline (search → screen → PDFs → AI extraction with evidence → checks).
  Screening kept 210 papers, but free PDFs were available for only 28.

**Decided**
- Our own designed experiments must be the core data; outside data can only help.

---

## 2026-11-26 - Phased training; Phase 1 and Phase 2 built

**Did**
- Split training into phases: each phase adds data closer to the target and is kept only if it helps.
- **Phase 1** (general metals on biochar): Jaffari et al. (Sr, Ba, Co) + Mendeley Pb/Cd → 1,636 rows,
  38 biochars. 598 rows excluded with logged reasons (anions, background salts, pH above hydroxide
  precipitation, inconsistent Cd values).
- **Dropped literature mining** (too slow; too few accessible papers).
- **Phase 2** (open bridging data): WashU Nd/Dy/Yb on kaolinite (219 rows) + Sun et al. U on acid-treated
  biochar (509 rows).
- Feature schema extended: `acid_conc_M` (renamed from `hno3_conc_M`), `adsorbent_is_mineral`,
  `ionic_strength_M`, `co_ree_mmol_L`, `hydrolysis_logK1`.

**Found (CatBoost, user's Mac)**
- Phase 1, new biochar: R²(log) 0.77, typical error 1.46×. Absolute levels do not transfer between labs.
- Phase 2, Nd never seen: 1.2× (without ion properties) to 1.5× (with); Phase 1 alone 4.5×.
- Phase 2, new acid-treated biochar: Sun only 1.47× → + Phase 1 1.38× (first evidence that Phase 1 helps).
- Ion properties made Nd predictions worse with CatBoost (no effect with scikit-learn).

**Decided**
- Keep Phase 1 and Phase 2. Phase 3 will compare: start from the Phase 1 vs the Phase 2 model, with vs
  without ion properties, scored by hiding our own biochars.
- Limit noted: rare earths in training are only on a mineral, so "rare earth" and "mineral" are confounded.

---

## 2026-11-27 - GitHub repository

**Did**
- Wrote a README for outside readers (diagram, data sources, results figures) and this research log.
- Created the GitHub repository and pushed the code, data, reports and figures. Own lab data and trained
  model files are excluded (`.gitignore`).

**Next**
- Design the Phase 3 experiments (about 10 biochars: pyrolysis temperature × HNO₃ concentration incl. 0 M;
  BET, CHNO, pHpzc; mixed Nd+Pr pH and concentration series).
- Build the Phase 3 data template and scripts.
- Optional: add the WashU goethite dataset (doi:10.7936/6rxs-103702).

---

## Template (copy below this line)

```
## YYYY-MM-DD - Short title

**Did**
-

**Found**
-

**Decided**
-

**Next**
-
```
