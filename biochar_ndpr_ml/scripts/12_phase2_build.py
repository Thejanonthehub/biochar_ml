"""Phase 2, step 1 - build the open "bridging" dataset (no literature mining needed).

Run:  python scripts/12_phase2_build.py

Sources (data/raw/):
  * analogue/washu_kaolinite_2025/  Nd, Dy, Yb on kaolinite KGa-2 (Ramazanova et al. 2025, doi:10.7936/6rxs-108281)
  * sun_2025_acid_biochar_U/        U(VI) on acid-modified biochar (Sun et al., GitHub)
  * analogue/washu_goethite_2024/   optional - Nd, Dy, Yb on goethite (doi:10.7936/6rxs-103702), not converted yet
Writes data/processed/phase2_dataset.csv, phase2_excluded_rows.csv and outputs/phase2/data_summary.md
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bcml import config as C  # noqa: E402
from bcml import phases as P  # noqa: E402

OUT = C.OUT / "phase2"
OUT.mkdir(parents=True, exist_ok=True)
C.PROCESSED.mkdir(parents=True, exist_ok=True)
df, ex = P.build_phase2()
df.to_csv(P.PHASE2_CSV, index=False)
ex.to_csv(P.PHASE2_EXCLUDED_CSV, index=False)

tab = df.groupby(["source", "metal"]).agg(rows=("qe_mg_g", "size"), materials=("biochar_id", "nunique"),
                                          pH_min=("ph", "min"), pH_max=("ph", "max"),
                                          qe_min_mmol_g=(P.TARGET, "min"), qe_max_mmol_g=(P.TARGET, "max"))
lines = ["# Phase 2 dataset - rare earths on kaolinite + U(VI) on acid-modified biochar", "",
         f"**{len(df)} rows: {', '.join(f'{k} {v}' for k, v in df['source'].value_counts().items())}**", "",
         tab.round(4).to_markdown(), "",
         "## Rows excluded (all listed in data/processed/phase2_excluded_rows.csv)", "",
         ex.groupby(["source", "excluded_reason"]).size().to_frame("rows").to_markdown(), "",
         "## Feature coverage", "",
         (df[P.PHASE_FEATURES].notna().mean() * 100).round(0).astype(int).to_frame("% rows filled").to_markdown(),
         "", "## Notes",
         "- Kaolinite uptake (qe) = % adsorbed x total REE / solid loading (0.2 g/L). Checked against the "
         "authors' Kd values: median ratio ~1.0; rows that differ by > 1.5x are flagged in the 'flags' column.",
         "- Kaolinite fixed conditions from the readme: 0.2 g/L, 24 h, open to air. Temperature 'room "
         "temperature' is entered as 22 C (assumption). KGa-2 surface area 23.5 m2/g (Clay Minerals Society).",
         "- Kaolinite precipitation: the authors' own solubility flag is used instead of the generic pH limit.",
         "- Kaolinite rows with citrate, oxalate, CaCl2 or CO2-free air were dropped (no matching inputs in your "
         "experiments). Rows in a 1-100 mM NaCl background are kept and 'ionic_strength_M' records it.",
         "- Mixed Nd+Dy+Yb batches are kept; 'co_ree_mmol_L' = the two OTHER REEs, approximated as 2x the "
         "row's own total concentration.",
         "- Sun et al.: composites (BDC/MoS2-PO4, HA-Fe3O4/BC) removed; acid type codes are undocumented, so "
         "only the acid CONCENTRATION is used (acid_conc_M). O/C recomputed as atomic from wt%. The source file "
         "is MICE-imputed (some values were filled statistically by the authors). No contact time is given.",
         "- Activation S/L ratio and H/C are empty in Phase 2 (not reported)."]
if P.WASHU_GOETHITE_DIR.exists():
    lines.append("- A goethite folder was found but is NOT used yet: a converter has to be written for its files.")
(OUT / "data_summary.md").write_text("\n".join(lines))
print("\n".join(lines[:6]))
print(f"\nSaved {P.PHASE2_CSV.relative_to(C.ROOT)} ({len(df)} rows); exclusions: {len(ex)} rows")
