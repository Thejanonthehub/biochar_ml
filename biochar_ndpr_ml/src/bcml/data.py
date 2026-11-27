"""Loading and harmonising literature + lab data into one schema."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Columns a bench chemist fills in (natural units). See data/lab/lab_data_TEMPLATE.csv
LAB_COLUMNS = [
    "sample_id", "batch_id", "biochar_id", "metal",
    "pyro_temp_C", "heat_rate_C_min", "hold_time_h",
    "acid_type", "acid_conc_mol_L", "acid_time_h", "acid_temp_C", "post_modified",
    "ssa_m2_g", "c_wt_pct", "o_wt_pct", "o_c_mass_ratio", "ph_pzc",
    "ph", "temp_K", "c0_mg_L", "ce_mg_L", "dose_g_L", "qe_mg_g",
    "co_metals", "notes",
]


# --------------------------------------------------------------------------
# Reference tables
# --------------------------------------------------------------------------
def metal_table() -> pd.DataFrame:
    return pd.read_csv(C.METAL_CSV).set_index("metal")


def acid_map() -> dict:
    m = pd.read_csv(C.ACID_MAP_CSV)
    return dict(zip(m["sun_code"].astype(int), m["acid_type"].astype(str)))


def add_metal_descriptors(df: pd.DataFrame) -> pd.DataFrame:
    mt = metal_table()
    unknown = set(df["metal"].unique()) - set(mt.index)
    if unknown:
        raise ValueError(f"Metals not in {C.METAL_CSV.name}: {sorted(unknown)}. Add a row for them.")
    for col in C.ADSORBATE:
        df[col] = df["metal"].map(mt[col]).astype(float)
    return df


# --------------------------------------------------------------------------
# Literature: Sun et al. acid-modified biochar / U(VI), 589 records
# --------------------------------------------------------------------------
def load_sun() -> pd.DataFrame:
    raw = pd.read_excel(C.SUN_XLSX)
    amap = acid_map()
    df = pd.DataFrame({
        "biochar_id": "sun:" + raw["Biochar"].astype(str),
        "reference": "sun" + raw["Refs."].astype(str),
        "metal": "U",
        "pyro_temp_C": raw["Pyro_Temp"],
        "heat_rate_C_min": raw["Heat_R"],
        "hold_time_h": raw["Hold_D"],
        "acid_type": raw["Acid_Type"].astype(int).map(amap),
        "acid_conc_mol_L": raw["Acid_C"],
        "acid_time_h": raw["Acid_T"],
        "acid_temp_C": raw["Acid_Temp"],
        "post_modified": raw["Seq_P_M"],
        "ssa_m2_g": raw["SSA"],
        "o_c_mass_ratio": raw["O/C"],
        "ph_pzc": raw["pHpzc"],
        "ph": raw["pH"],
        "temp_K": raw["T"],
        "c0_mg_L": raw["C0"],
        "dose_g_L": raw["SLR"],
        "qe_mg_g": raw["Qe"],
        # extra descriptors kept for later experiments (not in the default feature set)
        "tpv_cm3_g": raw["TPV"],
        "c_wt_pct": raw["C%"],
        "o_wt_pct": raw["O%"],
    })
    df["source"] = "sun2025_U_acid_biochar"
    if C.EXCLUDE_COMPOSITES:
        df = df[~raw["Biochar"].isin(C.COMPOSITE_BIOCHARS)].copy()
    return _finalise(df)


def load_jaffari() -> pd.DataFrame:
    """Jaffari et al. 2023 (3,757 points, ORGANIC emerging contaminants).

    Loaded for reference only. It is not merged into the Nd/Pr model because
    (1) the adsorbates are organic molecules (pi-pi / hydrophobic mechanisms,
    not metal complexation) and (2) it has no acid-modification or pHpzc fields.
    """
    return pd.read_csv(C.JAFFARI_CSV)


# --------------------------------------------------------------------------
# Lab data
# --------------------------------------------------------------------------
def load_lab(path) -> pd.DataFrame:
    raw = pd.read_csv(path, comment="#")
    missing = [c for c in LAB_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Lab file is missing columns: {missing}. Start from {C.LAB_TEMPLATE.name}.")
    df = raw.copy()
    # O/C mass ratio from wt% if not given directly
    oc = df["o_wt_pct"] / df["c_wt_pct"]
    df["o_c_mass_ratio"] = df["o_c_mass_ratio"].fillna(oc)
    # qe from mass balance if not given directly: qe = (C0 - Ce) / dose
    qe_mb = (df["c0_mg_L"] - df["ce_mg_L"]) / df["dose_g_L"]
    df["qe_mg_g"] = df["qe_mg_g"].fillna(qe_mb)
    df["acid_type"] = df["acid_type"].astype(str).str.strip()
    df["metal"] = df["metal"].astype(str).str.strip()
    df["biochar_id"] = "lab:" + df["biochar_id"].astype(str)
    df["reference"] = "lab"
    df["source"] = "lab"
    df = df[df["qe_mg_g"].notna()].copy()
    return _finalise(df)


# --------------------------------------------------------------------------
def _finalise(df: pd.DataFrame) -> pd.DataFrame:
    df = add_metal_descriptors(df)
    mw = df["molar_mass_g_mol"]
    df["c0_mmol_L"] = df["c0_mg_L"] / mw
    df[C.TARGET] = df["qe_mg_g"] / mw
    df["acid_type"] = df["acid_type"].fillna("none").astype(str)
    return df.reset_index(drop=True)


def quality_report(df: pd.DataFrame) -> str:
    """Plain-text data quality notes for the harmonised literature table."""
    lines = []
    lines.append(f"Rows: {len(df)}; distinct biochars: {df['biochar_id'].nunique()}; "
                 f"distinct references: {df['reference'].nunique()}")
    feat_dups = df.duplicated(subset=C.FEATURES).sum()
    lines.append(f"Rows with identical inputs to another row (different/same Qe): {feat_dups}")
    lines.append("Rows per biochar (min/median/max): "
                 f"{df.groupby('biochar_id').size().min()}/"
                 f"{int(df.groupby('biochar_id').size().median())}/"
                 f"{df.groupby('biochar_id').size().max()}")
    if "c_wt_pct" in df:
        odd = df.loc[df["c_wt_pct"] < 20, "biochar_id"].unique()
        if len(odd):
            lines.append(f"Biochars with C < 20 wt% (check: composite or EDS-based): {list(odd)}")
        same = (df.drop_duplicates("biochar_id")
                  .groupby(["c_wt_pct", "o_wt_pct"])["biochar_id"].apply(list))
        same = same[same.apply(len) > 1]
        for ids in same:
            lines.append(f"Identical C/O composition (likely imputed): {ids}")
        ratio = (df["o_wt_pct"] / df["c_wt_pct"]) / df["o_c_mass_ratio"]
        lines.append("O/C column vs O%/C% (1.0 = mass ratio): median "
                     f"{ratio.median():.2f}, range {ratio.min():.2f}-{ratio.max():.2f}")
    hr0 = (df["heat_rate_C_min"] == 0).mean()
    lines.append(f"Heating rate recorded as 0 in {hr0:.0%} of rows (probably 'not reported' or "
                 "hydrothermal); treated as a value, not as missing.")
    lines.append("Acid types: " + ", ".join(f"{k}={v}" for k, v in df["acid_type"].value_counts().items()))
    return "\n".join(lines)


def suggested_ranges(df: pd.DataFrame) -> dict:
    """Suggested input ranges for the GUI (Sun et al. approach):
    min-max for compact features, 5th-95th percentile for long-tailed ones."""
    out = {}
    for col in C.GUI_FEATURES:
        if col in C.CATEGORICAL:
            out[col] = sorted(df[col].unique().tolist())
            continue
        s = df[col].astype(float)
        skew = s.skew()
        if abs(skew) > 1.0:
            lo, hi, kind = s.quantile(0.05), s.quantile(0.95), "5th-95th percentile"
        else:
            lo, hi, kind = s.min(), s.max(), "min-max"
        out[col] = (float(lo), float(hi), kind)
    return out
