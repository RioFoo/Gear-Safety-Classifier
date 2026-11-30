from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT_DIR / "Dataset" / "train.xlsx"
TEST_PATH = ROOT_DIR / "Dataset" / "test.xlsx"
MODEL_PATH = ROOT_DIR / "models" / "gear_safety_classifier.joblib"
PREDICTIONS_CSV = ROOT_DIR / "outputs" / "gear_test_predictions.csv"

FEATURES = [
    "module_mm",
    "teeth",
    "face_width_mm",
    "torque_Nm",
    "rpm",
    "tensile_strength_MPa",
    "operating_temp_C",
]
TARGET = "high_risk"

RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.40  # Safety-first threshold chosen to minimize missed High Risk gears

# Reference gears from Gear_Safety_Classifier.pdf
GEAR_A = {
    "module_mm": 4.0,
    "teeth": 36,
    "face_width_mm": 30.0,
    "torque_Nm": 60.0,
    "rpm": 1200.0,
    "tensile_strength_MPa": 700.0,
    "operating_temp_C": 50.0,
}

GEAR_B = {
    "module_mm": 2.5,
    "teeth": 24,
    "face_width_mm": 20.0,
    "torque_Nm": 150.0,
    "rpm": 2000.0,
    "tensile_strength_MPa": 500.0,
    "operating_temp_C": 90.0,
}
