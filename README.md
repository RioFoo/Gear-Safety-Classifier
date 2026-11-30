# Gear Safety Classifier

Predicts whether a spur gear design is **Safer (0)** or **High Risk (1)** from 7 design inputs using a log-transformed Logistic Regression model (`ln(x)` + `StandardScaler`).

## Folder Structure

```text
pro -3/
├── Dataset/
│   ├── train.xlsx                          # 80% training data (480 gears)
│   └── test.xlsx                           # 20% test data (120 gears)
├── src/
│   ├── gear_config.py                      # Paths, 7 features, threshold, Gear A & B
│   ├── excel_data_loader.py                # Excel reader
│   ├── gear_physics_formulas.py            # 6-step Safety Index hand formulas
│   └── train_gear_classifier.py            # Model comparison & training
├── models/
│   └── gear_safety_classifier.joblib       # Saved trained model
├── outputs/
│   └── gear_test_predictions.csv           # Row-by-row test.xlsx percentage predictions
├── gear_safety_classifier_solution.py      # Standalone ML solution file (for PDF submission)
├── Gear_Safety_Classifier_Report.pdf       # 2-page submission report (for PDF submission)
├── test_pdf_predictor.py                   # Evaluates test.xlsx with % scores & matrix values
├── streamlit_app.py                        # Interactive web UI
├── Gear_Safety_Classifier.pdf              # Hackathon rules & formulas
└── requirements.txt
```

## How to Run

1. **Run the standalone hackathon submission script (Steps 1–8):**
   ```bash
   python gear_safety_classifier_solution.py
   ```

2. **Train and save the modular model:**
   ```bash
   python -m src.train_gear_classifier
   ```

3. **Evaluate on `Dataset/test.xlsx` (percentage scores + confusion matrix):**
   ```bash
   python test_pdf_predictor.py
   ```

4. **Launch the interactive web app:**
   ```bash
   streamlit run streamlit_app.py
   ```
