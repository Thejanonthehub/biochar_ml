# Early prototype (24-25 Nov 2026) - kept for reference

This was the first version of the pipeline. It was trained on the Sun et al. uranium dataset and
fine-tuned on **synthetic** Nd/Pr numbers to test the code. It is superseded by the phased
pipeline (scripts 10-13) described in the main README. The DEMO model and its figures mean nothing
scientifically.

| Stage | What runs | Script |
|---|---|---|
| Data engineering + harmonisation | literature -> one schema, lab template | `scripts/01_build_dataset.py` |
| Base pre-training + model comparison | tuned gradient-boosting model, 5-fold CV | `scripts/02_train_base.py` |
| Sample-weighted fine-tuning | literature + lab rows, weight chosen by validation | `scripts/03_finetune.py` |
| Explainable AI | SHAP, permutation importance, PDP/ICE | `scripts/04_explain.py` |
| Deployment | Streamlit predictor with a 95 % interval and range warnings | `app/streamlit_app.py` |

## 1. One-time setup (Windows)

1. Install **Python 3.11 or 3.12** from python.org. On the first installer screen, tick
   **"Add python.exe to PATH"**.
2. Unzip this folder somewhere simple, e.g. `C:\research\biochar_ndpr_ml`.
3. Open **Command Prompt** in that folder: in File Explorer, click the address bar,
   type `cmd`, press Enter.
4. Create a private Python environment and install the packages (takes a few minutes):

   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

   Every time you come back later, open Command Prompt in the folder again and run
   `.venv\Scripts\activate` first. You will see `(.venv)` at the start of the line.

(macOS/Linux: same steps, but activate with `source .venv/bin/activate`.)

## 2. Test that everything works (synthetic data)

```
python scripts/run_all.py --demo
streamlit run app/streamlit_app.py
```

The first command trains everything (about 2–5 min). The second opens the predictor
in your browser. The demo model is trained on **invented numbers** in
`data/lab/DUMMY_lab_data_for_testing_only.csv`. It only proves the code runs.

## 3. Use your own lab data

1. Open `data/lab/lab_data_TEMPLATE.csv` in Excel. Delete the example row and enter one row
   per adsorption measurement. Notes on the columns:
   - `batch_id`: one isotherm/pH series. `biochar_id`: one physical char (same synthesis).
     Validation holds out whole biochars, so name these consistently.
   - `metal`: `Nd` or `Pr`. For a mixed Nd+Pr solution, enter **two rows** (one per metal) and
     list the other metal in `co_metals`.
   - `o_c_mass_ratio`: leave blank and fill `c_wt_pct` + `o_wt_pct`. It is computed as
     **O wt% ÷ C wt%** (a mass ratio, matching the literature data; not an atomic ratio).
   - `qe_mg_g`: leave blank if you fill `ce_mg_L`. It is then computed as (C₀ − Cₑ)/dose.
   - `post_modified`: 1 = HNO₃ treatment after pyrolysis, 0 = before.
2. Save as **CSV** with the name `data/lab/lab_data.csv`.
3. Run `python scripts/run_all.py`, then `streamlit run app/streamlit_app.py`.

You need lab data from **at least 3 different biochars**. 5 or more is better.

## 4. Where results go

- `outputs/metrics/` holds tables: model comparison, hyperparameter search, fine-tuning strategies, data-quality notes.
- `outputs/figures/` holds plots: parity, prediction distributions, permutation importance, PDP, SHAP.
- `outputs/models/` holds the trained models (`.pkl`) that the app loads.

## 5. CatBoost vs. the fallback

The plan specifies **CatBoost**. If CatBoost is installed, every script uses it automatically.
If not, scripts use scikit-learn's **HistGradientBoosting** (the same kind of algorithm) so
nothing breaks. Force one with `--backend catboost` or `--backend sklearn` on
`02_train_base.py`. `03_finetune.py` uses whatever the base model used. Only CatBoost
adds the extra `warmstart` fine-tuning strategy, which continues boosting the base model on
lab rows.

Read `docs/PROJECT_NOTES.md` before writing anything up. It covers dataset caveats,
results so far, and open questions.

---
