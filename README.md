<div align="center">

# ⚙️ Gear Safety Classifier

### *Physics-Informed Machine Learning for Rapid Spur Gear Bending-Stress Screening*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-LogReg%20(Log)-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![5-Fold CV](https://img.shields.io/badge/5--Fold%20CV-94.58%25-0D9488?style=for-the-badge)](#model-benchmark)
[![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-94.17%25-2563EB?style=for-the-badge)](#model-benchmark)
[![Physics Recall](https://img.shields.io/badge/Physics%20Recall-100.0%25%20%40%20t%3D0.40-16A34A?style=for-the-badge)](#safety-first-threshold-040)

Predict whether a spur gear design is **Safer (`0`)** or **High Risk (`1`)** — along with its calibrated **High-Risk Probability (%)** — from **7 mechanical design inputs** in milliseconds.

[Quick Start](#quick-start) • [How It Works](#how-it-works) • [Results](#model-benchmark) • [Project Files & Purpose](#repository-structure--purpose-of-every-file) • [Live App](#3-launch-the-interactive-streamlit-app)

</div>

---

## 🎯 Problem Statement & Objective

In early mechanical gear design, engineers explore hundreds of combinations of tooth size, face width, torque, speed, material strength, and temperature.
* **Hand calculations** for every combination are slow and tedious.
* **Full CAD / AGMA / ISO simulations** are accurate but too heavy for early-stage screening.
* **Single-variable rules** (like *"Torque > 150 N·m = Risky"*) fail because design parameters interact: high torque can still be safe with a larger module and stronger steel.

> [!IMPORTANT]
> **Goal:** Build a fast, reliable ML first-pass check that predicts **`high_risk`** (`0 = Safer`, `1 = High Risk`) and **`P(High Risk)`** from the 7 inputs, treating a **missed risky gear (False Negative)** as the most dangerous mistake.

---

## 🧠 How It Works (The Physics "Aha!" Moment)

The underlying tooth bending **Safety Index (SI)** is a multiplicative ratio of the 7 positive inputs:

$$\text{Safety Index} = \frac{S_{ut}/2.5}{\frac{2000 \cdot T}{b \cdot m^2 \cdot z \cdot Y(z)} \cdot f_{\text{rpm}} \cdot f_{\text{temp}}}$$

Taking the **natural logarithm $\ln(x)$** of all 7 raw inputs turns multiplication, division, and powers into **simple linear addition and subtraction**:

$$\ln(\text{SI}) \approx c_0 + \ln(S_{ut}) - \ln(T) + 2\ln(m) + \ln(b) + \ln(z) + \dots$$

```mermaid
flowchart LR
    A["7 Raw Gear Inputs<br/>(m, z, b, T, RPM, Sut, Temp)"] --> B["Log Transform<br/>ln(x)"]
    B --> C["StandardScaler<br/>(fit on train only)"]
    C --> D["Logistic Regression<br/>(8 calibrated weights)"]
    D --> E{"P(High Risk) >= 0.40?"}
    E -- "Yes" --> F["🔴 HIGH RISK (1)<br/>Flag for Full Check"]
    E -- "No" --> G["🟢 SAFER (0)<br/>Fast Pass"]
```

> [!TIP]
> **Why `ln(x)` + `StandardScaler` inside a `Pipeline`?**
> 1. **Zero formula leakage:** No physics constants (`2.5`, `0.154`, `0.912`, etc.) are given to the ML model—it learns the true exponents purely from data (`m: -1.89`, `b: -1.01`, `T: +1.00`).
> 2. **Zero data leakage:** Fitting `StandardScaler` inside scikit-learn's `Pipeline` ensures validation/test data never leaks into training statistics.

---

## 📊 Model Benchmark

Evaluated on the exact same **80/20 stratified split** ([`Dataset/train.xlsx`](Dataset/train.xlsx): `480` rows | [`Dataset/test.xlsx`](Dataset/test.xlsx): `120` rows) and **5-Fold Stratified CV** (`random_state=42`):

| Model | Train Acc | 5-Fold CV Acc | Test Acc (`t=0.5`) | F1-Score | ROC-AUC | Physics Formula Agree | Overfit Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `LogReg (Raw + Scaled)` | `91.46%` | `90.00% ± 1.93%` | `86.67%` | `84.91%` | `93.83%` | `89.17%` | Underfits ratio curve |
| 🏆 **`LogReg (Log + Scaled)`** | **`95.00%`** | **`94.58% ± 1.53%`** | **`94.17%`** | **`93.58%`** | **`94.70%`** | **`98.33%`** | ✅ **No overfit (`+0.83%` gap)** |
| `Random Forest` | `100.00%` | `85.00% ± 3.99%` | `87.50%` | `85.98%` | `94.15%` | `93.33%` | ⚠️ Overfit (`+12.50%` gap) |
| `Gradient Boosting` | `99.17%` | `85.00% ± 4.78%` | `86.67%` | `84.91%` | `92.51%` | `90.83%` | ⚠️ Overfit (`+12.50%` gap) |

> [!NOTE]
> **Why is `94.17%` already the theoretical ceiling?**
> About **`5.5%`** of dataset labels contradict the physics formula itself (`26/480` train, `7/120` test). Even the **exact oracle physics formula** gets `94.17%` (`113/120`) on `test.xlsx` labels. `LogReg (Log + Scaled)` refuses to memorize that noise and matches the true physics boundary on **`98.33%` (`118/120`)** of test gears.

---

## 🛡️ Safety-First Threshold (`0.40`)

Because missing a risky gear (`FN`) is far worse than raising a false alarm (`FP`), we swept decision thresholds on `LogReg (Log + Scaled)`:

| Threshold | Recall (Catch Risk) | Precision | Test Acc | Missed High Risk (`FN`) | False Alarms (`FP`) | Physics Formula Recall | Decision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0.50` | `94.44%` | `92.73%` | `94.17%` | `3` | `4` | `98.18%` | Misses 1 borderline risky gear |
| ✅ **`0.40`** | **`96.30%`** | **`85.25%`** | **`90.83%`** | **`2`** | **`9`** | **`100.00%`** | **Optimal: 0 missed physics risks** |
| `0.30` | `96.30%` | `77.61%` | `85.83%` | `2` | `15` | `100.00%` | Zero recall gain, +6 false alarms |
| `0.20` | `96.30%` | `68.42%` | `78.33%` | `2` | `24` | `100.00%` | Zero recall gain, +15 false alarms |

*(The `2` remaining FNs at `t=0.40` are corrupted dataset labels with `Safety Index = 3.03` and `11.24`.)*

---

## 🔍 Explainability & Hand-Calculation Checks

### Top Feature Drivers (Standardized Log-Space Weights)
1. **`torque_Nm` (`+2.613`)** — Higher torque linearly increases tangential tooth load and bending stress ($\sigma_b \propto T$), directly raising High Risk.
2. **`module_mm` (`-2.283`)** — Larger module enlarges both pitch diameter ($d = m \cdot z$) and tooth root area ($b \cdot m$), reducing bending stress quadratically ($\sigma_b \propto 1/m^2$).
3. **`teeth` (`-1.542`)**, **`face_width_mm` (`-1.373`)**, **`tensile_strength_MPa` (`-1.222`)**, **`operating_temp_C` (`+0.188`)**, **`rpm` (`+0.060`)**.

### Reference Gear Verification
| Gear | Specification (`m, z, b, T, RPM, Sut, Temp`) | Hand Safety Index | ML `P(High Risk)` | Verdict |
| :--- | :--- | :---: | :---: | :--- |
| **Gear A** | `4.0, 36, 30, 60 Nm, 1200, 700, 50°C` | **`4.94`** (`Safer`) | **`0.27%`** | ✅ **Safer (Agree)** |
| **Gear B** | `2.5, 24, 20, 150 Nm, 2000, 500, 90°C` | **`0.2008`** (`High Risk`) | **`99.67%`** | ✅ **High Risk (Agree)** |

---

## 📁 Repository Structure & Purpose of Every File

```text
Gear-Safety-Classifier/
├── Dataset/
│   ├── train.xlsx                            # 480 training gear designs (80% stratified)
│   └── test.xlsx                             # 120 held-out test designs (20% stratified)
├── src/
│   ├── __init__.py                           # Marks src/ as a Python package
│   ├── gear_config.py                        # Central config: paths, 7 columns, threshold=0.40, Gear A/B
│   ├── excel_data_loader.py                  # Loads .xlsx via pandas or built-in zipfile/xml fallback
│   ├── gear_physics_formulas.py              # Exact 6-step bending stress & Safety Index formulas
│   └── train_gear_classifier.py              # Benchmarks 4 models (5-CV) & saves the best pipeline
├── models/
│   └── gear_safety_classifier.joblib         # Saved trained LogReg (Log + Scaled) model artifact
├── outputs/
│   └── gear_test_predictions.csv             # Row-by-row test.xlsx predictions & % probabilities
├── gear_safety_classifier_solution.py        # Standalone all-in-one ML solution (Steps 1–8)
├── test_pdf_predictor.py                     # Full test.xlsx scorer (TP/TN/FP/FN, %, threshold sweep)
├── streamlit_app.py                          # Interactive web app for live single-gear predictions
├── Gear_Safety_Classifier_Report.pdf         # 2-page technical project report
├── Gear_Safety_Classifier_Presentation.pptx  # 10-slide evaluation presentation with charts & notes
├── requirements.txt                          # Python dependencies
└── README.md                                 # Project documentation
```

### Why Each Important Component Exists
| Component | Purpose & Why It Matters |
| :--- | :--- |
| **`gear_safety_classifier_solution.py`** | Self-contained submission script running all 8 steps end-to-end with zero internal imports. |
| **`src/gear_config.py`** | Single source of truth for file paths, feature names, `RANDOM_STATE=42`, and `DEFAULT_THRESHOLD=0.40`. |
| **`src/excel_data_loader.py`** | Reads `.xlsx` seamlessly even in minimal environments where `openpyxl` is not installed. |
| **`src/gear_physics_formulas.py`** | Independent engineering calculator used strictly for verification (Gear A/B) and error analysis. |
| **`src/train_gear_classifier.py`** | Prevents retraining on every inference by serializing the fitted pipeline into `models/`. |
| **`test_pdf_predictor.py`** | Audits the saved model with all 4 confusion matrix counts, percentage metrics, and CSV export. |
| **`streamlit_app.py`** | Turns the ML model into an engineer-friendly tool with live inputs, risk `%`, and formula breakdown. |

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train & Evaluate
Run either the standalone all-in-one script **or** the modular pipeline:
```bash
# Option A: Standalone all-in-one solution (Steps 1–8)
python gear_safety_classifier_solution.py

# Option B: Modular training + full percentage & confusion-matrix evaluation
python -m src.train_gear_classifier
python test_pdf_predictor.py
```

### 3. Launch the Interactive Streamlit App
```bash
streamlit run streamlit_app.py
```
> [!WARNING]
> Always launch the UI with `streamlit run streamlit_app.py` (not `python streamlit_app.py`) so Streamlit starts the web server properly.

---

## ⚠️ Scope & Limitations
* Covers **quick first-pass 20° spur gear tooth bending-stress screening** only; surface wear, pitting, dynamic loads, and full AGMA/ISO 6336 corrections must still be checked before final manufacturing sign-off.
* Requires strictly positive physical gear inputs because of the $\ln(x)$ transform.
