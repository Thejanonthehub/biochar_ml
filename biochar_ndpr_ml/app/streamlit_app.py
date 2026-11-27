"""Biochar adsorption capacity (qe) predictor - Streamlit GUI (slides 12-13).

Run from the project folder:   streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bcml import data as D  # noqa: E402
from bcml.predict import available_models, load_bundle, predict_qe  # noqa: E402

st.set_page_config(page_title="Biochar qe predictor", layout="wide")
st.title("Biochar adsorption capacity (qₑ) predictor")

models = available_models()
if not models:
    st.error("No trained model found. Run scripts/01, 02 (and 03) first - see README.")
    st.stop()

with st.sidebar:
    choice = st.selectbox("Model", list(models), help="ndpr_model = fine-tuned on your lab data")
    bundle = load_bundle(models[choice])
    st.caption(bundle["trained_on"])
    st.caption(f"Backend: {bundle['backend']}  ·  strategy: {bundle.get('strategy', 'base')}")
    metals = D.metal_table().index.tolist()
    default_metal = "Nd" if bundle["kind"] != "base" else "U"
    metal = st.selectbox("Metal", metals, index=metals.index(default_metal))

if bundle.get("is_demo"):
    st.warning("This model was fine-tuned on SYNTHETIC test data. Its numbers mean nothing - "
               "use it only to check that the app works.")

rng = bundle["ranges"]


def num(label, key, default, unit="", step=None, fmt=None):
    r = rng.get(key)
    help_txt = f"Suggested range: {r[0]:.4g} - {r[1]:.4g} ({r[2]})" if isinstance(r, tuple) else None
    return st.number_input(f"{label} {unit}".strip(), value=float(default), step=step, format=fmt,
                           help=help_txt, key=key)


c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("1 · Preparation")
    pyro = num("Pyrolysis temperature", "pyro_temp_C", 500, "(°C)", 10.0)
    heat = num("Heating rate", "heat_rate_C_min", 10, "(°C/min)", 1.0)
    hold = num("Holding time", "hold_time_h", 2, "(h)", 0.5)
    acid_opts = sorted(set(D.acid_map().values()) | {"HNO3"})
    acid = st.selectbox("Acid type", acid_opts, index=acid_opts.index("HNO3"))
    acid_c = num("Acid concentration", "acid_conc_mol_L", 2, "(mol/L)", 0.5)
    acid_t = num("Acid treatment time", "acid_time_h", 6, "(h)", 1.0)
    acid_temp = num("Acid treatment temperature", "acid_temp_C", 80, "(°C)", 5.0)
    post = st.radio("Acid treatment done", [1, 0], format_func=lambda v: "after pyrolysis" if v else
                    "before pyrolysis (impregnation)", horizontal=True)
with c2:
    st.subheader("2 · Physicochemical")
    ssa = num("BET surface area", "ssa_m2_g", 150, "(m²/g)", 10.0)
    oc = num("O/C mass ratio (O wt% ÷ C wt%)", "o_c_mass_ratio", 0.30, "", 0.01, "%.3f")
    pzc = num("pH at point of zero charge", "ph_pzc", 3.0, "", 0.1)
with c3:
    st.subheader("3 · Adsorption")
    ph = num("Solution pH", "ph", 5.0, "", 0.5)
    temp = num("Temperature", "temp_K", 298, "(K)", 5.0)
    c0 = st.number_input("Initial concentration C₀ (mg/L)", value=50.0, step=5.0)
    dose = num("Adsorbent dose", "dose_g_L", 1.0, "(g/L)", 0.1)

inputs = dict(pyro_temp_C=pyro, heat_rate_C_min=heat, hold_time_h=hold, acid_type=acid,
              acid_conc_mol_L=acid_c, acid_time_h=acid_t, acid_temp_C=acid_temp, post_modified=post,
              ssa_m2_g=ssa, o_c_mass_ratio=oc, ph_pzc=pzc, ph=ph, temp_K=temp, c0_mg_L=c0, dose_g_L=dose)

if st.button("Predict qₑ", type="primary"):
    out = predict_qe(bundle, inputs, metal)
    a, b = st.columns(2)
    a.metric(f"Predicted qₑ for {metal}", f"{out['qe_mg_g']:.1f} mg/g")
    b.metric("95 % prediction interval", f"{out['lower_mg_g']:.1f} - {out['upper_mg_g']:.1f} mg/g")
    max_possible = c0 / dose if dose > 0 else float("inf")
    if out["qe_mg_g"] > max_possible:
        st.error(f"Prediction exceeds the mass-balance limit C₀/dose = {max_possible:.1f} mg/g "
                 "(100 % removal). Treat it as unreliable.")
    for w in out["warnings"]:
        st.warning(w)
    st.caption("A wide interval means these conditions are poorly covered by the training data.")
