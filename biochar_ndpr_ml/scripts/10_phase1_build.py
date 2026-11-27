"""Phase 1, step 1 - build the analogue-metal dataset (metal cations on biochar).

Run:  python scripts/10_phase1_build.py

Sources (data/raw/analogue/):
  * Jaffari et al. (UNIST), github.com/ZeeshanHJ/Transformer_models_prediction  - Sr, Ba, Co (Fe excluded, see below)
  * Mendeley Data doi:10.17632/ftwh7wzzy8.1 (Yue 2024)                          - Pb, Cd
Writes data/processed/phase1_dataset.csv, phase1_excluded_rows.csv and outputs/phase1/data_summary.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bcml import config as C  # noqa: E402
from bcml import phases as P  # noqa: E402

OUT = C.OUT / "phase1"
OUT.mkdir(parents=True, exist_ok=True)
C.PROCESSED.mkdir(parents=True, exist_ok=True)
df, ex = P.build_phase1()
df.to_csv(P.PHASE1_CSV, index=False)
ex.to_csv(P.PHASE1_EXCLUDED_CSV, index=False)

lines = ["# Phase 1 dataset - metal cations on biochar", ""]
tab = df.groupby(["source", "metal"]).agg(rows=("qe_mg_g", "size"), biochars=("biochar_id", "nunique"),
                                          qe_min_mg_g=("qe_mg_g", "min"), qe_max_mg_g=("qe_mg_g", "max")).round(2)
lines += [f"**{len(df)} rows, {df['biochar_id'].nunique()} distinct biochars, metals: "
          f"{', '.join(sorted(df['metal'].unique()))}**", "", tab.to_markdown(), "",
          "## Rows excluded (all listed in data/processed/phase1_excluded_rows.csv)", "",
          ex.groupby(["source", "excluded_reason"]).size().to_frame("rows").to_markdown(), "",
          "## Feature coverage", "",
          (df[P.PHASE_FEATURES].notna().mean() * 100).round(0).astype(int).to_frame("% rows filled").to_markdown(),
          "", "## Notes",
          "- Atomic O/C and H/C are recomputed from wt% for all sources (Jaffari's columns are mass ratios).",
          "- Mendeley pyrolysis time has no unit in the source; assumed hours.",
          "- Mendeley biochar H > 8 wt% (physically implausible) is blanked, so H/C is missing for those rows.",
          "- Fe(III) rows were all measured at pH 7, where Fe(OH)3 precipitates: excluded. Phase 1 therefore "
          "contains only divalent cations; trivalent behaviour (Nd3+, Pr3+) must come from Phase 2.",
          "- Activation fields and pHpzc are empty in Phase 1 (pristine chars, not reported).",
          "- Ion descriptors are approximate literature values: data/reference/ree_descriptors.csv."]
(OUT / "data_summary.md").write_text("\n".join(lines))
print("\n".join(lines[:6]))
print(f"\nSaved {P.PHASE1_CSV.relative_to(C.ROOT)} ({len(df)} rows); exclusions: {len(ex)} rows")
