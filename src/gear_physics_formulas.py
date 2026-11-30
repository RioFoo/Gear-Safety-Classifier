import numpy as np
import pandas as pd


def calculate_safety_index(df):
    """Apply the 6-step bending stress and Safety Index equations from the PDF."""
    m = df["module_mm"].astype(float)
    z = df["teeth"].astype(float)
    b = df["face_width_mm"].astype(float)
    T = df["torque_Nm"].astype(float)
    rpm = df["rpm"].astype(float)
    Sut = df["tensile_strength_MPa"].astype(float)
    temp = df["operating_temp_C"].astype(float)

    d = m * z
    Wt = (2.0 * T * 1000.0) / d
    Y = 0.154 - 0.912 / z
    sigma_b = Wt / (b * m * Y)

    sigma_allow = Sut / 2.5
    speed_factor = 1.0 + 0.00005 * (rpm - 500.0)
    temp_factor = 1.0 + 0.0015 * np.maximum(temp - 40.0, 0.0)
    sigma_eff = sigma_b * speed_factor * temp_factor

    safety_index = sigma_allow / sigma_eff

    return pd.DataFrame(
        {
            "d_mm": d,
            "Wt_N": Wt,
            "Y": Y,
            "sigma_b_MPa": sigma_b,
            "sigma_allow_MPa": sigma_allow,
            "speed_factor": speed_factor,
            "temp_factor": temp_factor,
            "sigma_eff_MPa": sigma_eff,
            "safety_index": safety_index,
            "formula_high_risk": (safety_index < 1.0).astype(int),
        },
        index=df.index,
    )
