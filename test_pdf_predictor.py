import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.gear_config import DEFAULT_THRESHOLD, FEATURES, GEAR_A, GEAR_B, MODEL_PATH, PREDICTIONS_CSV, TARGET, TEST_PATH
from src.excel_data_loader import load_excel
from src.gear_physics_formulas import calculate_safety_index


def show_metrics(y_true, y_prob, formula_hr, threshold, title):
    """Print confusion matrix (TP, TN, FP, FN) and percentage evaluation scores."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total = len(y_true)

    acc = accuracy_score(y_true, y_pred) * 100
    bal_acc = balanced_accuracy_score(y_true, y_pred) * 100
    prec = precision_score(y_true, y_pred) * 100
    rec = recall_score(y_true, y_pred) * 100
    spec = (tn / (tn + fp)) * 100
    f1 = f1_score(y_true, y_pred) * 100
    auc = roc_auc_score(y_true, y_prob) * 100
    phys_agree = accuracy_score(formula_hr, y_pred) * 100
    phys_rec = recall_score(formula_hr, y_pred) * 100

    print(f"\n{title} (Threshold = {threshold * 100:.0f}%)")
    print("=" * 70)
    print("  Confusion Matrix (All 4 Values):")
    print(f"    True Negatives  (TN, Safer correctly flagged)     : {tn:3d} ({tn/total*100:5.2f}%)")
    print(f"    False Positives (FP, False alarm)               : {fp:3d} ({fp/total*100:5.2f}%)")
    print(f"    False Negatives (FN, Missed High Risk)          : {fn:3d} ({fn/total*100:5.2f}%)")
    print(f"    True Positives  (TP, High Risk correctly caught): {tp:3d} ({tp/total*100:5.2f}%)")

    print("\n  Percentage Scores:")
    print(f"    Accuracy                  : {acc:6.2f}%  ({int(tp + tn)}/{total})")
    print(f"    Balanced Accuracy         : {bal_acc:6.2f}%")
    print(f"    Precision (High Risk)     : {prec:6.2f}%")
    print(f"    Recall / Sensitivity      : {rec:6.2f}%")
    print(f"    Specificity (Safer)       : {spec:6.2f}%")
    print(f"    F1-Score                  : {f1:6.2f}%")
    print(f"    ROC-AUC                   : {auc:6.2f}%")
    print(f"    Physics Formula Agreement : {phys_agree:6.2f}%")
    print(f"    Physics Formula Recall    : {phys_rec:6.2f}%")

    print("\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=["Safer (0)", "High Risk (1)"], digits=4))


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run 'python -m src.train_gear_classifier' first.")

    saved = joblib.load(MODEL_PATH)
    model = saved["model"]

    test_df = load_excel(TEST_PATH)
    X_test, y_test = test_df[FEATURES], test_df[TARGET].astype(int)

    prob_hr = model.predict_proba(X_test)[:, 1]
    phys = calculate_safety_index(test_df)

    print("=" * 70)
    print(f"TEST.XLSX EVALUATION  |  Model: {saved['model_name']}  |  Rows: {len(test_df)}")
    print("=" * 70)

    show_metrics(y_test, prob_hr, phys["formula_high_risk"], 0.50, "1) Standard Cutoff")
    show_metrics(y_test, prob_hr, phys["formula_high_risk"], DEFAULT_THRESHOLD, "2) Safety-First Cutoff (Recommended)")

    # Threshold sweep required by PDF Step 5
    print("3) Threshold Comparison (All Scores in % + Matrix Values)")
    print("-" * 78)
    print("Thresh | Accuracy | Precision | Recall  | F1-Score |  TP |  TN |  FP |  FN")
    for th in [0.50, 0.40, 0.30, 0.20]:
        pred = (prob_hr >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        print(
            f"  {th*100:3.0f}% |  {accuracy_score(y_test, pred)*100:5.2f}%  |  "
            f"{precision_score(y_test, pred)*100:6.2f}%  | {recall_score(y_test, pred)*100:6.2f}% |  "
            f"{f1_score(y_test, pred)*100:6.2f}% |  {tp:2d} |  {tn:2d} |  {fp:2d} |  {fn:2d}"
        )

    # Gear A & Gear B check required by PDF Step 7
    print("\n4) PDF Gear Checks (Gear A & Gear B)")
    print("-" * 70)
    for name, gear in [("Gear A", GEAR_A), ("Gear B", GEAR_B)]:
        gdf = pd.DataFrame([gear])[FEATURES]
        si = float(calculate_safety_index(gdf)["safety_index"].iloc[0])
        p = float(model.predict_proba(gdf)[0, 1]) * 100
        ml_label = "High Risk" if (p / 100.0) >= DEFAULT_THRESHOLD else "Safer"
        hand_label = "High Risk" if si < 1.0 else "Safer"
        print(f"  {name}: Hand SI = {si:.4f} ({hand_label}) | Model P(Risk) = {p:5.2f}% ({ml_label})")

    # Error analysis required by PDF Step 8
    pred_05 = (prob_hr >= 0.50).astype(int)
    model_vs_formula = test_df[pred_05 != phys["formula_high_risk"]].index.tolist()
    odd_labels = test_df[y_test != phys["formula_high_risk"]].index.tolist()
    print("\n5) Error Analysis Summary")
    print("-" * 70)
    print(f"  Model (t=50%) vs Physics Formula disagreements: rows {model_vs_formula} (boundary SI ~ 1.0)")
    print(f"  Odd labels (Dataset label != Physics Formula) : {len(odd_labels)}/{len(test_df)} rows {odd_labels}")

    # Export row-by-row predictions with percentage probabilities
    PREDICTIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    out = test_df.copy()
    out["safety_index_formula"] = phys["safety_index"].round(4)
    out["prob_safer_pct"] = ((1.0 - prob_hr) * 100).round(2)
    out["prob_high_risk_pct"] = (prob_hr * 100).round(2)
    out["predicted_class"] = (prob_hr >= DEFAULT_THRESHOLD).astype(int)
    out["predicted_label"] = out["predicted_class"].map({0: "Safer", 1: "High Risk"})
    out.to_csv(PREDICTIONS_CSV, index=False)
    print(f"\nSaved full row-level predictions -> {PREDICTIONS_CSV}")


if __name__ == "__main__":
    main()
