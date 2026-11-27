"""Phased training: shared schema + converters for each data source.

Phase 1  analogue metal cations on biochar (Jaffari et al. UNIST set, Mendeley Pb/Cd set)
Phase 2  open bridging data: rare earths (Nd, Dy, Yb) on kaolinite (WashU 2025) + U(VI) on
         acid-modified biochar (Sun et al.) - teaches REE chemistry and acid-treatment effects
Phase 3  your own HNO3-water-hyacinth Nd/Pr data (fine-tuning, added when measured)

Every phase uses the SAME feature list, so a model from one phase can be continued in the next.
Features that a phase does not have are left blank (NaN); tree models handle that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Ion descriptor table (charge, ionic radius, electronegativity, molar mass) - edit values here.
DESCRIPTORS_CSV = C.REF / "ree_descriptors.csv"
RAW_ANALOGUE = C.RAW / "analogue"
JAFFARI_XLSX = RAW_ANALOGUE / "jaffari_2025_HMI" / "HMI_data.xlsx"
MENDELEY_XLSX = RAW_ANALOGUE / "mendeley_ftwh7wzzy8_PbCd" / "Supplementary_Material.xlsx"
PHASE1_CSV = C.PROCESSED / "phase1_dataset.csv"
PHASE1_EXCLUDED_CSV = C.PROCESSED / "phase1_excluded_rows.csv"

# ---- one feature list for all phases (your feature list, in canonical units) -------------
# acid_conc_M = concentration of the activating acid (HNO3 in your experiments; 0 = not acid-treated).
# adsorbent_is_mineral = 0 for biochar, 1 for a mineral (kaolinite/goethite in Phase 2).
MATERIAL_FEATURES = ["pyrolysis_temp_C", "pyrolysis_time_min", "acid_conc_M", "activation_time_h",
                     "activation_temp_C", "activation_s_l_g_mL", "sbet_m2_g", "o_c_atomic", "h_c_atomic",
                     "ph_pzc", "adsorbent_is_mineral"]
# ionic_strength_M = background salt (blank if not reported); co_ree_mmol_L = OTHER rare earths in the
# same solution (e.g. Pr when Nd is the target in a mixed Nd+Pr test; 0 for single-metal tests).
CONDITION_FEATURES = ["c0_mmol_L", "ph", "dose_g_L", "contact_time_min", "ads_temp_C", "ionic_strength_M",
                      "co_ree_mmol_L"]
ION_FEATURES = ["ion_charge", "ionic_radius_A", "electronegativity", "hydrolysis_logK1"]
PHASE_FEATURES = MATERIAL_FEATURES + CONDITION_FEATURES + ION_FEATURES
TARGET = "qe_mmol_g"
GROUP = "biochar_id"
LOG_EPS = 1e-5          # mmol/g; Sr uptake goes down to ~1e-4 mmol/g, so a smaller offset than before

# Approximate pH above which the metal hydroxide starts to precipitate at mg/L levels.
# Rows above it mix precipitation with adsorption, so they are excluded (set to None to keep all).
PRECIPITATION_PH = {"Fe": 3.5, "Pb": 6.5, "Cu": 6.5, "Zn": 7.5, "Cd": 8.5, "Ni": 8.5, "Co": 8.5,
                    "La": 7.5, "Ce": 7.5, "Pr": 7.5, "Nd": 7.5, "Sm": 7.5, "Eu": 7.5, "Gd": 7.5,
                    "Dy": 7.5, "Yb": 7.5, "Y": 7.5, "U": 7.0, "Sr": None, "Ba": None}


def descriptors() -> pd.DataFrame:
    return pd.read_csv(DESCRIPTORS_CSV).set_index("metal")


def _atomic(num_wt, den_wt, num_mass):
    return (num_wt / num_mass) / (den_wt / 12.011)


def finalise(df: pd.DataFrame) -> pd.DataFrame:
    """Add ion descriptors, molar units, atomic ratios; make sure every feature column exists."""
    d = descriptors()
    for col in ION_FEATURES + ["molar_mass_g_mol"]:
        df[col] = df["metal"].map(d[col]).astype(float)
    df["c0_mmol_L"] = df["c0_mg_L"] / df["molar_mass_g_mol"]
    df[TARGET] = df["qe_mg_g"] / df["molar_mass_g_mol"]
    for col in ("c_wt_pct", "o_wt_pct", "h_wt_pct"):
        if col not in df:
            df[col] = np.nan            # e.g. minerals: carbon ratios do not apply
    df["o_c_atomic"] = _atomic(df["o_wt_pct"], df["c_wt_pct"], 15.999)
    df["h_c_atomic"] = _atomic(df["h_wt_pct"], df["c_wt_pct"], 1.008)
    defaults = {"adsorbent_is_mineral": 0.0, "co_ree_mmol_L": 0.0}   # biochar, single-metal test
    for col in PHASE_FEATURES:
        if col not in df:
            df[col] = defaults.get(col, np.nan)
    return df


def precipitation_filter(df: pd.DataFrame):
    lim = df["metal"].map(lambda m: PRECIPITATION_PH.get(m))
    bad = lim.notna() & (df["ph"] > lim.astype(float))
    if "precip_checked_by_authors" in df:          # sources that did their own solubility calculation
        bad &= df["precip_checked_by_authors"] != True  # noqa: E712
    return df[~bad].copy(), df[bad].assign(excluded_reason="pH above hydroxide precipitation limit")


# ------------------------------------------------------------------------------------------
# Jaffari et al. (UNIST) - github.com/ZeeshanHJ/Transformer_models_prediction, HMI_data.xlsx
# ------------------------------------------------------------------------------------------
JAFFARI_METALS = {"Sr(II)": "Sr", "Ba(II)": "Ba", "Co(II)": "Co", "Fe(III)": "Fe"}   # cations only
JAFFARI_MODIFICATION = {   # inferred from sample codes - metadata only, NOT a model feature
    "BPB": "none?", "PBPB": "modified (unknown)", "CBC500": "none?", "SCG": "none?", "PAC": "activated?",
    "Fe@SCG": "metal_loaded (Fe)", "RCWB-P": "unknown", "RCWB-HP": "unknown", "RCWB-NHP": "unknown",
    "SCWB-P": "none?", "SCWB-A": "activated?", "PB": "none?", "PB-Ox": "oxidised",
    "PB-Ox-A": "oxidised + activated", "SCGB": "none?", "Bi@SCGB": "metal_loaded (Bi)"}
JAFFARI_CITATION = ("Jaffari ZH, Abbas A, Kim C-M, Kwak J, Son C, Lee Y-G, Kim S, Chon K, Cho KH. "
                    "Transformer-based deep learning models for adsorption capacity prediction of heavy metal "
                    "ions toward biochar-based adsorbents. Data: github.com/ZeeshanHJ/Transformer_models_prediction "
                    "(HMI_data.xlsx, commit 086671f). Check the journal reference in the repository/paper.")


def load_jaffari():
    raw = pd.read_excel(JAFFARI_XLSX)
    raw["row_in_source"] = raw.index + 2
    excluded = []
    keep = raw["inorganics"].isin(JAFFARI_METALS)
    excluded.append(raw[~keep].assign(excluded_reason="anion or non-metal target (I, Cr(VI), Mn(VII))"))
    raw = raw[keep]
    clean = (raw["Ion Concentration (M)"] == 0) & (raw["DOM"] == 0)
    excluded.append(raw[~clean].assign(excluded_reason="background electrolyte or DOM added (not in schema)"))
    raw = raw[clean]
    df = pd.DataFrame({
        "source": "jaffari_HMI", "citation": JAFFARI_CITATION, "row_in_source": raw["row_in_source"],
        "biochar_id": "jaffari:" + raw["Adsorbent"].astype(str), "material_label": raw["Adsorbent"],
        "feedstock": raw["Feedstock"], "modification_note": raw["Adsorbent"].map(JAFFARI_MODIFICATION),
        "metal": raw["inorganics"].map(JAFFARI_METALS),
        "pyrolysis_temp_C": raw["Pyrolysis_temp"], "pyrolysis_time_min": raw["Pyrolysis_time (min)"],
        "c_wt_pct": raw["C"], "h_wt_pct": raw["H"], "o_wt_pct": raw["O"],
        "sbet_m2_g": raw["Surface area"], "ph": raw["solution pH"], "c0_mg_L": raw["Ci"],
        "dose_g_L": raw["g/L"], "contact_time_min": raw["Adsorption_time (min)"],
        "ads_temp_C": raw["adsorption_temp"], "qe_mg_g": raw["qe"], "qe_source": "reported",
        "flags": "reported H/C, O/C were mass ratios - atomic ratios recomputed from wt%",
    })
    ex = pd.concat(excluded)[["row_in_source", "Adsorbent", "inorganics", "excluded_reason"]]
    return finalise(df), ex.assign(source="jaffari_HMI")


# ------------------------------------------------------------------------------------------
# Mendeley Data doi:10.17632/ftwh7wzzy8.1 - Pb and Cd adsorption by biochar
# ------------------------------------------------------------------------------------------
MENDELEY_CITATION = ("Yue W. (2024) Adsorption data of heavy metals lead and cadmium by biochar. "
                     "Mendeley Data, V1. doi:10.17632/ftwh7wzzy8.1")
H_MAX_WT = 8.0      # biochar H above this is physically implausible -> H (and H/C) blanked


def _mendeley_sheet(sheet: str) -> pd.DataFrame:
    raw = pd.read_excel(MENDELEY_XLSX, sheet_name=sheet, header=None)
    group = raw.iloc[1].ffill()
    names = []
    for j in range(raw.shape[1]):
        sub = raw.iloc[3, j] if pd.notna(raw.iloc[3, j]) else raw.iloc[2, j]
        sub = str(sub).split("（")[0].split("(")[0].strip()
        prefix = "biochar_" if str(group[j]) == "Biochar" and sub.startswith(("Element", "Volatile", "Fixed", "Ash")) \
            else ("biomass_" if str(group[j]) == "Biomass" and sub.startswith(("Element", "Volatile", "Fixed", "Ash"))
                  else "")
        names.append(prefix + sub)
    df = raw.iloc[4:].copy()
    df.columns = names
    df["row_in_source"] = df.index + 1
    return df


def load_mendeley():
    rows, excluded = [], []
    for sheet, metal in (("Pb Adsorption Data", "Pb"), ("Cd Adsorption Data", "Cd")):
        d = _mendeley_sheet(sheet)
        name = d.columns[0]
        blank = d[name].isna()
        excluded.append(d[blank].assign(excluded_reason="blank row or mean/SD summary row")[["row_in_source"]]
                        .assign(excluded_reason="blank row or mean/SD summary row", sheet=sheet))
        d = d[~blank]
        num = lambda c: pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(np.nan, index=d.index)  # noqa: E731
        vol_mL, mass_mg = num("Liquid volume"), num("Biomass addition")
        dose = mass_mg / vol_mL                      # mg/mL == g/L
        c0 = num("Initial heavy metal concentration")
        qe = num("Qe")
        qsrc = pd.Series(np.where(qe.notna(), "reported Qe", ""), index=d.index)
        if "Qt" in d:
            qt = num("Qt")
            qsrc = qsrc.where(qe.notna() | qt.isna(), "reported Qt")
            qe = qe.fillna(qt)
        ce = num("Ce/Ct") if "Ce/Ct" in d else num("Ce")
        from_ce = qe.isna() & ce.notna() & (dose > 0)
        qe = qe.where(~from_ce, (c0 - ce) / dose)
        qsrc = qsrc.where(~from_ce, "computed (C0-Ce)/dose")
        rem = num("Removal rate")
        from_rem = qe.isna() & rem.notna() & (dose > 0)
        qe = qe.where(~from_rem, rem / 100 * c0 / dose)
        qsrc = qsrc.where(~from_rem, "computed from removal %")
        T = num("Pyrolysis temperature")
        h = num("biochar_Element H")
        flags = np.where(h > H_MAX_WT, f"biochar H > {H_MAX_WT} wt% (implausible) - H/C blanked", "")
        h = h.where(h <= H_MAX_WT)
        src_kind = d["Data sources"].astype(str)
        flags = [";".join(x for x in (f, "pyrolysis time assumed to be in h") if x) for f in flags]
        out = pd.DataFrame({
            "source": "mendeley_PbCd", "citation": MENDELEY_CITATION, "row_in_source": d["row_in_source"],
            "sheet": sheet, "origin_in_source": src_kind,
            "biochar_id": "mendeley:" + d[name].astype(str) + "@" + T.fillna(-1).astype(int).astype(str)
                          .replace("-1", "T?") + "C@" + num("Specific Surface Area)").round(2).astype(str) + "m2g",
            "material_label": d[name], "feedstock": d[name], "modification_note": "none (pristine)",
            "metal": metal, "pyrolysis_temp_C": T, "pyrolysis_time_min": num("Pyrolysis time") * 60,
            "c_wt_pct": num("biochar_Element C"), "h_wt_pct": h, "o_wt_pct": num("biochar_Element O"),
            "sbet_m2_g": num("Specific Surface Area)"), "ph": num("Solution pH"), "c0_mg_L": c0,
            "dose_g_L": dose, "contact_time_min": num("Adsorption time"), "ads_temp_C": num("Adsorption temperature"),
            "ce_mg_L": ce, "removal_pct": rem, "qe_mg_g": qe, "qe_source": qsrc, "flags": flags,
            "acid_conc_M": 0.0,
        })
        rows.append(out)
    df = pd.concat(rows, ignore_index=True)
    df["biochar_id"] = df["biochar_id"].fillna("mendeley:unknown")
    # (a) Ce and removal % must agree: removal = (C0 - Ce) / C0. Rows where they do not are
    #     internally inconsistent (in the Cd sheet some 'Ce' cells hold the REMOVED concentration).
    rem_calc = 100 * (df["c0_mg_L"] - df["ce_mg_L"]) / df["c0_mg_L"]
    incons = df["ce_mg_L"].notna() & df["removal_pct"].notna() & ((rem_calc - df["removal_pct"]).abs() > 5)
    # (b) an uptake computed from Ce / removal must not exceed twice the largest REPORTED uptake of the
    #     same biochar and metal (catches isotherm rows inconsistent with that biochar's kinetic data).
    reported = df["qe_source"].str.startswith("reported")
    cap = df[reported].groupby(["biochar_id", "metal"])["qe_mg_g"].max()
    cap_row = df.set_index(["biochar_id", "metal"]).index.map(lambda k: cap.get(k, np.nan))
    implaus = (~reported) & pd.notna(cap_row) & (df["qe_mg_g"] > 2 * np.asarray(cap_row, dtype=float))
    ex_extra = [df[incons].assign(excluded_reason="Ce and removal % disagree (internally inconsistent row)"),
                df[implaus & ~incons].assign(excluded_reason="computed qe > 2x the max reported qe of this biochar")]
    df = df[~incons & ~implaus]
    # mass balance: uptake cannot exceed C0/dose (100 % removal)
    over = df["qe_mg_g"] > 1.10 * df["c0_mg_L"] / df["dose_g_L"]
    miss = df["qe_mg_g"].isna()
    ex_rows = [pd.concat(excluded)] + ex_extra
    ex_rows.append(df[over].assign(excluded_reason="qe > C0/dose (more than 100 % removal)"))
    ex_rows.append(df[miss].assign(excluded_reason="no uptake value"))
    df = df[~over & ~miss]
    ex = pd.concat(ex_rows, ignore_index=True)
    keep_cols = [c for c in ("row_in_source", "sheet", "material_label", "metal", "excluded_reason") if c in ex]
    return finalise(df), ex[keep_cols].assign(source="mendeley_PbCd")


def build_phase1():
    j, jex = load_jaffari()
    m, mex = load_mendeley()
    df = pd.concat([j, m], ignore_index=True)
    df, pex = precipitation_filter(df)
    pex = pex[["source", "row_in_source", "material_label", "metal", "ph", "excluded_reason"]]
    zero = df[TARGET] <= 0
    zex = df[zero].assign(excluded_reason="zero/negative uptake")[["source", "row_in_source", "metal",
                                                                  "excluded_reason"]]
    df = df[~zero].reset_index(drop=True)
    excluded = pd.concat([jex, mex, pex, zex], ignore_index=True)
    return df, excluded


# ==========================================================================================
# PHASE 2 - open "bridging" data (no literature mining)
#   (a) WashU kaolinite: Nd, Dy, Yb on kaolinite KGa-2  -> rare-earth (3+) chemistry, pH edges
#   (b) Sun et al.: U(VI) on acid-modified biochar      -> effect of acid activation on a biochar
#   (c) WashU goethite: slot reserved, converter added when the files are supplied
# ==========================================================================================
PHASE2_CSV = C.PROCESSED / "phase2_dataset.csv"
PHASE2_EXCLUDED_CSV = C.PROCESSED / "phase2_excluded_rows.csv"
WASHU_KAOL_DIR = RAW_ANALOGUE / "washu_kaolinite_2025"
WASHU_GOETHITE_DIR = RAW_ANALOGUE / "washu_goethite_2024"
WASHU_KAOL_CITATION = (
    "Ramazanova E, Sharma N, Flynn ED, Stagg O, Catalano JG, Giammar DE (2025). Adsorption of REEs to "
    "Kaolinite via Ion Exchange and Surface Complexation as a Function of Water Chemistry [dataset]. "
    "Washington University in St. Louis Research Data. doi:10.7936/6rxs-108281 (CC BY 4.0). "
    "Article: ACS Earth Space Chem., doi:10.1021/acsearthspacechem.4c00389")
# Fixed conditions stated in the dataset readme, plus the KGa-2 surface area from the Clay Minerals
# Society source-clay data (N2 BET 23.50 m2/g; van Olphen & Fripiat data handbook).
KAOLINITE_FIXED = {"dose_g_L": 0.2, "contact_time_min": 24 * 60, "sbet_m2_g": 23.5,
                   "ads_temp_C": 22.0}   # readme says "room temperature"; 22 C is an assumption
SUN_CITATION = ("Sun et al. - U(VI) adsorption on acid-modified biochar; data from GitHub "
                "stephanieee528/Biochar_Adsorption_Predictor (merge_dataset_MICE.xlsx, commit 6504cef). "
                "Take the journal reference from the paper before citing.")
# Sun's 'Seq_P_M' (1 = acid treatment after pyrolysis, 0 = acid impregnation before) is undocumented.
# Set True to keep only post-pyrolysis treatment, which is closer to HNO3 activation of a finished char.
SUN_POST_MODIFIED_ONLY = False


def load_sun_phase2():
    raw = pd.read_excel(C.SUN_XLSX)
    raw["row_in_source"] = raw.index + 2
    excluded = []
    comp = raw["Biochar"].isin(C.COMPOSITE_BIOCHARS)
    excluded.append(raw[comp].assign(excluded_reason="composite adsorbent (uptake dominated by the added phase)"))
    raw = raw[~comp]
    if SUN_POST_MODIFIED_ONLY:
        pre = raw["Seq_P_M"] != 1
        excluded.append(raw[pre].assign(excluded_reason="acid applied before pyrolysis (SUN_POST_MODIFIED_ONLY)"))
        raw = raw[~pre]
    df = pd.DataFrame({
        "source": "sun_U_acid_biochar", "citation": SUN_CITATION, "row_in_source": raw["row_in_source"],
        "biochar_id": "sun:" + raw["Biochar"].astype(str), "material_label": raw["Biochar"],
        "modification_note": "acid code " + raw["Acid_Type"].astype(str) + ", Seq_P_M=" + raw["Seq_P_M"].astype(str),
        "metal": "U", "pyrolysis_temp_C": raw["Pyro_Temp"], "pyrolysis_time_min": raw["Hold_D"] * 60,
        "acid_conc_M": raw["Acid_C"], "activation_time_h": raw["Acid_T"], "activation_temp_C": raw["Acid_Temp"],
        "c_wt_pct": raw["C%"], "o_wt_pct": raw["O%"], "h_wt_pct": np.nan,
        "sbet_m2_g": raw["SSA"], "ph_pzc": raw["pHpzc"], "ph": raw["pH"], "c0_mg_L": raw["C0"],
        "dose_g_L": raw["SLR"], "ads_temp_C": raw["T"] - 273.15, "qe_mg_g": raw["Qe"], "qe_source": "reported",
        "adsorbent_is_mineral": 0.0, "co_ree_mmol_L": 0.0,
        "flags": "MICE-imputed source file; contact time not reported; O/C recomputed as atomic from wt%",
    })
    over = df["qe_mg_g"] > 1.10 * df["c0_mg_L"] / df["dose_g_L"]
    excluded.append(df[over].assign(excluded_reason="qe > C0/dose (more than 100 % removal)"))
    df = df[~over]
    excluded = [e.assign(material_label=e["Biochar"] if "Biochar" in e else e["material_label"])
                [["row_in_source", "material_label", "excluded_reason"]] for e in excluded]
    ex = pd.concat(excluded, ignore_index=True)
    return finalise(df), ex.assign(source="sun_U_acid_biochar", metal="U")


def load_washu_kaolinite():
    frames = []
    for fname, mixed in (("adsorption_data_separate_batch.csv", False), ("adsorption_data_mixed_batch.csv", True)):
        d = pd.read_csv(WASHU_KAOL_DIR / fname)
        d["row_in_source"] = d.index + 2
        d["file"] = fname
        d["mixed"] = mixed
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    raw["Experiment_ID"] = raw["Experiment_ID"].astype(str).str.strip()
    raw["REE"] = raw["REE"].astype(str).str.strip()
    rules = [
        (raw["%adsorbed"].isna() | raw["TOT REE (mol/L)"].isna() | raw["pH"].isna(), "no uptake value"),
        (raw["Precipitation"].astype(str).str.strip().str.lower() == "yes",
         "authors' solubility calculation predicts REE precipitation"),
        (raw["TOT Citrate (mol/L)"] > 0, "citrate added (organic ligand, not in schema)"),
        (raw["TOT Oxalate (mol/L)"] > 0, "oxalate added (organic ligand, not in schema)"),
        (raw["TOT CaCl2 (mol/L)"] > 0, "CaCl2 background (competing Ca2+, not in schema)"),
        (raw["Partial pressure CO2 (atm)"] < 1e-4, "CO2-free atmosphere (open lab beakers are not CO2-free)"),
        (raw["%adsorbed"] < raw["%adsorbed (uncertainty)"],
         "% adsorbed smaller than its own uncertainty (not distinguishable from zero)"),
    ]
    reason = pd.Series("", index=raw.index)
    for mask, why in rules:
        reason = reason.where((reason != "") | ~mask.fillna(False), why)
    ex = raw[reason != ""].assign(excluded_reason=reason[reason != ""])
    raw = raw[reason == ""]

    mw = raw["REE"].map(descriptors()["molar_mass_g_mol"])
    c0_mmol = raw["TOT REE (mol/L)"] * 1000
    qe_mmol = raw["%adsorbed"] / 100 * c0_mmol / KAOLINITE_FIXED["dose_g_L"]
    # cross-check against the authors' Kd: q = Kd (L/kg) x Ce (umol/L) -> umol/kg -> mmol/g
    qe_kd = 10 ** raw["logKd"] * raw["Dissolved conc (umol/L)"] / 1e6
    ratio = (qe_mmol / qe_kd.where(qe_kd > 0)).astype(float)   # Ce below detection -> no check possible
    flags = np.where((ratio > 1.5) | (ratio < 1 / 1.5), "qe from % adsorbed and from Kd differ > 1.5x", "")
    flags = [";".join(x for x in (f, "ads. temperature assumed 22 C (readme: room temperature)",
                                  "mixed Nd+Dy+Yb batch; co-REE = 2 x own total (approx.)" if m else "") if x)
             for f, m in zip(flags, raw["mixed"])]
    df = pd.DataFrame({
        "source": "washu_kaolinite", "citation": WASHU_KAOL_CITATION,
        "row_in_source": raw["row_in_source"], "sheet": raw["file"], "experiment": raw["Experiment_ID"],
        "biochar_id": "washu:kaolinite KGa-2", "material_label": "kaolinite KGa-2", "feedstock": "mineral",
        "modification_note": "none (mineral)", "metal": raw["REE"],
        "ph": raw["pH"], "c0_mg_L": c0_mmol * mw, "qe_mg_g": qe_mmol * mw, "qe_source": "computed from % adsorbed",
        "ionic_strength_M": raw["Ionic strength (mol/L)"],
        "co_ree_mmol_L": np.where(raw["mixed"], 2 * c0_mmol, 0.0),
        "acid_conc_M": 0.0, "adsorbent_is_mineral": 1.0, "precip_checked_by_authors": True,
        "removal_pct": raw["%adsorbed"], "ce_mg_L": raw["Dissolved conc (umol/L)"] / 1000 * mw,
        "qe_ratio_pct_vs_kd": ratio, "flags": flags,
        **KAOLINITE_FIXED,
    })
    ex = ex.rename(columns={"REE": "metal", "file": "sheet", "Experiment_ID": "experiment", "pH": "ph"})
    return finalise(df), ex[["row_in_source", "sheet", "experiment", "metal", "ph", "excluded_reason"]] \
        .assign(source="washu_kaolinite")


def build_phase2():
    s, sex = load_sun_phase2()
    k, kex = load_washu_kaolinite()
    df = pd.concat([s, k], ignore_index=True)
    df, pex = precipitation_filter(df)
    pex = pex[["source", "row_in_source", "material_label", "metal", "ph", "excluded_reason"]]
    zero = df[TARGET] <= 0
    zex = df[zero].assign(excluded_reason="zero/negative uptake")[["source", "row_in_source", "metal",
                                                                  "excluded_reason"]]
    df = df[~zero].reset_index(drop=True)
    return df, pd.concat([sex, kex, pex, zex], ignore_index=True)


def source_weights(df: pd.DataFrame) -> np.ndarray:
    """Equal total weight per data source, so no single large source dominates training."""
    n = df["source"].map(df["source"].value_counts())
    w = 1.0 / n
    return (w / w.mean()).to_numpy()
