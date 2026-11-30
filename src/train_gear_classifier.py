import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.gear_config import DEFAULT_THRESHOLD, FEATURES, MODEL_PATH, RANDOM_STATE, TARGET, TEST_PATH, TRAIN_PATH
from src.excel_data_loader import load_excel


def get_candidate_models():
    """Models compared on the exact same 80/20 split and 5-fold CV."""
    return {
        "LogReg (Raw + Scaled)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "LogReg (Log + Scaled)": Pipeline([
            ("log", FunctionTransformer(np.log, validate=False)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def main():
    train_df = load_excel(TRAIN_PATH)
    test_df = load_excel(TEST_PATH)

    X_train, y_train = train_df[FEATURES], train_df[TARGET].astype(int)
    X_test, y_test = test_df[FEATURES], test_df[TARGET].astype(int)

    print(f"Train: {len(train_df)} rows (Safer={(y_train == 0).sum()}, High Risk={(y_train == 1).sum()})")
    print(f"Test : {len(test_df)} rows (Safer={(y_test == 0).sum()}, High Risk={(y_test == 1).sum()})\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = get_candidate_models()

    print("Model Comparison (5-Fold CV + Held-out Test Set):")
    print("-" * 82)
    for name, model in models.items():
        cv_acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
        model.fit(X_train, y_train)

        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        print(
            f"{name:22s} | CV: {cv_acc.mean()*100:5.2f}% (+/-{cv_acc.std()*100:.2f}%) | "
            f"Test: {accuracy_score(y_test, pred)*100:5.2f}% | "
            f"Prec: {precision_score(y_test, pred)*100:5.2f}% | "
            f"Rec: {recall_score(y_test, pred)*100:5.2f}% | "
            f"F1: {f1_score(y_test, pred)*100:5.2f}% | "
            f"AUC: {roc_auc_score(y_test, prob)*100:5.2f}%"
        )

    best_name = "LogReg (Log + Scaled)"
    best_model = models[best_name]

    print("\nFeature Importance (Standardized Log-Space Coefficients):")
    coefs = best_model.named_steps["clf"].coef_[0]
    for feat, coef in sorted(zip(FEATURES, coefs), key=lambda x: abs(x[1]), reverse=True):
        print(f"  {feat:22s}: {coef:+.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model_name": best_name, "model": best_model, "features": FEATURES, "threshold": DEFAULT_THRESHOLD},
        MODEL_PATH,
    )
    print(f"\nSaved best model ({best_name}) -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
