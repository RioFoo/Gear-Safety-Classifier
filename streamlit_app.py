import joblib
import pandas as pd
import streamlit as st

from src.gear_config import DEFAULT_THRESHOLD, FEATURES, GEAR_A, GEAR_B, MODEL_PATH
from src.gear_physics_formulas import calculate_safety_index


st.title("Gear Safety Classifier")
st.write("Enter the 7 gear design values below to check if the gear is **Safer** or **High Risk**.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Please run `python -m src.train_gear_classifier` first.")
    st.stop()

model = joblib.load(MODEL_PATH)["model"]

preset = st.radio("Load example gear:", ["Gear B (High Risk)", "Gear A (Safer)"], horizontal=True)
defaults = GEAR_A if preset == "Gear A (Safer)" else GEAR_B

with st.form("gear_form"):
    col1, col2 = st.columns(2)
    with col1:
        module_mm = st.number_input("module_mm (mm)", 0.5, 20.0, float(defaults["module_mm"]), 0.1)
        teeth = st.number_input("teeth (z)", 10, 200, int(defaults["teeth"]), 1)
        face_width_mm = st.number_input("face_width_mm (mm)", 1.0, 200.0, float(defaults["face_width_mm"]), 0.5)
        torque_Nm = st.number_input("torque_Nm (N·m)", 0.1, 2000.0, float(defaults["torque_Nm"]), 1.0)
    with col2:
        rpm = st.number_input("rpm", 1.0, 20000.0, float(defaults["rpm"]), 50.0)
        tensile_strength_MPa = st.number_input("tensile_strength_MPa (MPa)", 50.0, 3000.0, float(defaults["tensile_strength_MPa"]), 10.0)
        operating_temp_C = st.number_input("operating_temp_C (°C)", 0.1, 500.0, float(defaults["operating_temp_C"]), 1.0)
        threshold = st.slider("Risk Threshold", 0.10, 0.90, float(DEFAULT_THRESHOLD), 0.05)

    submitted = st.form_submit_button("Predict Gear Safety", type="primary")

if submitted:
    gear_df = pd.DataFrame([{
        "module_mm": module_mm,
        "teeth": teeth,
        "face_width_mm": face_width_mm,
        "torque_Nm": torque_Nm,
        "rpm": rpm,
        "tensile_strength_MPa": tensile_strength_MPa,
        "operating_temp_C": operating_temp_C,
    }])[FEATURES]

    prob_risk = float(model.predict_proba(gear_df)[0, 1])
    prob_safe = 1.0 - prob_risk
    phys = calculate_safety_index(gear_df).iloc[0]

    if prob_risk >= threshold:
        st.error(f"HIGH RISK (Class 1) — {prob_risk * 100:.2f}% Risk Probability")
    else:
        st.success(f"SAFER (Class 0) — {prob_safe * 100:.2f}% Safe Probability")

    c1, c2, c3 = st.columns(3)
    c1.metric("P(High Risk)", f"{prob_risk * 100:.2f}%")
    c2.metric("P(Safer)", f"{prob_safe * 100:.2f}%")
    c3.metric("Physics Safety Index", f"{phys['safety_index']:.2f}")

    with st.expander("Hand-Formula Breakdown"):
        st.write({
            "Pitch Diameter d (mm)": round(float(phys["d_mm"]), 2),
            "Tooth Load Wt (N)": round(float(phys["Wt_N"]), 2),
            "Lewis Factor Y": round(float(phys["Y"]), 4),
            "Bending Stress sigma_b (MPa)": round(float(phys["sigma_b_MPa"]), 2),
            "Effective Stress sigma_eff (MPa)": round(float(phys["sigma_eff_MPa"]), 2),
            "Allowable Stress sigma_allow (MPa)": round(float(phys["sigma_allow_MPa"]), 2),
            "Safety Index": round(float(phys["safety_index"]), 4),
        })
