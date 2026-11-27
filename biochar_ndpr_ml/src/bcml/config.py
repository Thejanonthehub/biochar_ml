"""Central configuration: paths, feature schema, and training settings.

Edit this file (not the scripts) when you want to change which features
are used, which literature samples are excluded, or the search ranges.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
LAB = DATA / "lab"
REF = DATA / "reference"
PROCESSED = DATA / "processed"
OUT = ROOT / "outputs"
MODELS = OUT / "models"
FIGURES = OUT / "figures"
METRICS = OUT / "metrics"

SUN_XLSX = RAW / "sun_2025_acid_biochar_U" / "merge_dataset_MICE.xlsx"
JAFFARI_CSV = RAW / "jaffari_2023_ECs" / "Raw_data.csv"
ACID_MAP_CSV = REF / "sun_acid_type_mapping.csv"
METAL_CSV = REF / "metal_descriptors.csv"

LAB_TEMPLATE = LAB / "lab_data_TEMPLATE.csv"
LAB_DUMMY = LAB / "DUMMY_lab_data_for_testing_only.csv"
LAB_REAL = LAB / "lab_data.csv"          # <- put your real measurements here

LITERATURE_PARQUET = PROCESSED / "literature_harmonised.csv"
LAB_PROCESSED = PROCESSED / "lab_harmonised.csv"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5

# --------------------------------------------------------------------------
# Unified feature schema (slide 4 + adsorbate descriptors)
# Names carry their units so nobody has to guess.
# --------------------------------------------------------------------------
PREPARATION = [
    "pyro_temp_C",          # pyrolysis temperature
    "heat_rate_C_min",      # heating rate
    "hold_time_h",          # pyrolysis holding time
    "acid_type",            # categorical: HNO3, H3PO4, ...
    "acid_conc_mol_L",      # acid concentration
    "acid_time_h",          # acid treatment time
    "acid_temp_C",          # acid treatment temperature
    "post_modified",        # 1 = acid treatment AFTER pyrolysis, 0 = before (Sun 'Seq_P_M')
]
PHYSICOCHEMICAL = [
    "ssa_m2_g",             # BET specific surface area
    "o_c_mass_ratio",       # O wt% / C wt%  (NOT atomic ratio - see docs)
    "ph_pzc",               # point of zero charge
]
ADSORPTION = [
    "ph",                   # solution pH
    "temp_K",               # adsorption temperature
    "c0_mmol_L",            # initial metal concentration (molar, so metals are comparable)
    "dose_g_L",             # adsorbent dosage (solid/liquid ratio)
]
# Descriptors of the metal ion. Constant inside a one-metal dataset, but they are
# what lets the model tell U(VI) from Nd(III)/Pr(III) once lab data is added.
ADSORBATE = [
    "ion_charge",
    "ionic_radius_A",
    "electronegativity",
    "hydrolysis_logK1",
    "molar_mass_g_mol",
]
CATEGORICAL = ["acid_type"]
FEATURES = PREPARATION + PHYSICOCHEMICAL + ADSORPTION + ADSORBATE

TARGET = "qe_mmol_g"           # model target (molar basis)
TARGET_MG = "qe_mg_g"          # reporting unit
GROUP_COL = "biochar_id"       # used for grouped (leave-biochar-out) validation
SOURCE_COL = "source"

# The 15 inputs shown in the GUI (slide 13). Adsorbate descriptors are filled
# automatically from the metal the user picks.
GUI_FEATURES = PREPARATION + PHYSICOCHEMICAL + ADSORPTION

# --------------------------------------------------------------------------
# Literature curation switches
# --------------------------------------------------------------------------
# Composite adsorbents whose uptake is likely dominated by the added phase,
# not the biochar surface. Set to True to drop them (recommended once you have
# checked the original papers). Default False keeps the published dataset intact.
EXCLUDE_COMPOSITES = False
COMPOSITE_BIOCHARS = ["BDC/MoS2-PO4", "HA-Fe3O4/BC"]

# --------------------------------------------------------------------------
# Hyperparameter search space (slide 7)
# --------------------------------------------------------------------------
SEARCH_SPACE = {
    "learning_rate": (0.01, 0.1),     # log-uniform
    "depth": (4, 10),                 # integer
    "l2_leaf_reg": (1.0, 10.0),       # uniform
    "iterations": (500, 1000),        # integer
}
N_SEARCH_ITER = 25

# Candidate weights for lab rows during fine-tuning (slide 6)
LAB_WEIGHT_GRID = [1, 2, 5, 10, 20, 50]

# Prediction interval
PI_LOWER, PI_UPPER = 0.025, 0.975
