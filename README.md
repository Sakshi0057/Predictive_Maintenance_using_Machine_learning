# Predictive Maintenance – Industrial Machine Failure Prediction

An end-to-end **Supervised Machine Learning Classification** project and **Streamlit** web application (**Predictive Maintenance – Machine Health Monitoring System**) that estimates whether an industrial machine will operate normally (`0`) or is likely to fail (`1`) from operating and sensor readings.

---

## 1. Project Overview & Problem Statement

Unexpected machine failures cause costly downtime, missed production targets, and expensive repairs. **Predictive maintenance** uses historical operating parameters and sensor readings to flag elevated failure risk *before* a breakdown occurs.

This repository implements a leakage-free ML workflow:
- Exploratory Data Analysis (EDA) on the **AI4I 2020 Predictive Maintenance Dataset**
- Stratified **60% / 20% / 20% Train / Validation / Test** splitting prior to preprocessing or resampling
- Reusable `scikit-learn` / `imbalanced-learn` preprocessing and training pipelines
- Comparison of a Dummy baseline alongside **Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost** using both **Class Weighting** and **SMOTE**
- Validation-only decision threshold tuning (`0.66`) prioritizing failure-class recall and precision balance
- One-time evaluation on the untouched held-out test set
- Global and local **SHAP** explainability
- An interactive multi-page **Streamlit** monitoring application ready for **Streamlit Community Cloud**

---

## 2. Dataset Details & Attribution

- **Dataset:** AI4I 2020 Predictive Maintenance Dataset
- **Source:** [UCI Machine Learning Repository – AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Citation / Attribution:** Stephan Matzka, *"Explainable Artificial Intelligence for Predictive Maintenance Applications"*, 2020 Third International Conference on Artificial Intelligence for Industries (AI4I).
- **Size & Balance:** `10,000` records, `14` columns, `0` missing values, `0` duplicate rows.
  - Normal Operation (`Machine failure = 0`): **9,661 (96.61%)**
  - Machine Failure (`Machine failure = 1`): **339 (3.39%)** — **28.5 : 1** class imbalance

### Input Features Used (6 Features)
| Column | Meaning | Unit / Values |
| :--- | :--- | :--- |
| `Type` | Machine / product quality variant | `L` (60.0%), `M` (29.97%), `H` (10.03%) |
| `Air temperature [K]` | Ambient air temperature | Kelvin (K) |
| `Process temperature [K]` | Process temperature | Kelvin (K) |
| `Rotational speed [rpm]` | Spindle rotational speed | RPM |
| `Torque [Nm]` | Applied rotational torque | Newton-metres (Nm) |
| `Tool wear [min]` | Accumulated tool wear | Minutes |

### Excluded Columns (Leakage Prevention)
- Identifiers: `UDI`, `Product ID`
- Target & post-hoc failure-mode flags: `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (excluding failure-mode indicators prevents target leakage).

---

## 3. Technology Stack & Workflow

- **Core Data & Visualization:** Python 3.12, Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning & Imbalance:** Scikit-learn, XGBoost, Imbalanced-learn (`SMOTE`)
- **Explainability:** SHAP (`PermutationExplainer` fallback compatible with XGBoost 3.x)
- **Web App & Serialization:** Streamlit, Joblib
- **Testing:** Pytest

---

## 4. Repository Structure

```text
predictive-maintenance/
│
├── data/
│   └── ai4i2020.csv                          # AI4I 2020 Predictive Maintenance dataset
├── notebooks/
│   └── EDA_and_Model_Development.ipynb       # Executed EDA & evaluation notebook
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                      # Leakage-free splitting, validation & ColumnTransformer
│   ├── eda.py                                # EDA statistics and chart generation
│   ├── train.py                              # Model training, validation selection & test evaluation
│   ├── evaluate.py                           # Metrics, threshold tuning, curves & SHAP artifacts
│   └── predict.py                            # Single, batch CSV & live SHAP prediction helpers
├── models/
│   └── best_model.pkl                        # Saved preprocessing + SMOTE + XGBoost pipeline
├── reports/
│   ├── eda_summary.json                      # Dataset EDA summary statistics
│   ├── model_comparison.csv                  # Validation metrics across all 9 candidate models
│   ├── evaluation_metrics.json               # Split metadata, tuned threshold & test metrics
│   ├── shap_values_summary.json              # Global & sample local SHAP attributions
│   └── figures/                              # EDA, evaluation & SHAP visualizations
├── tests/
│   └── test_prediction.py                    # Unit & integration tests (pytest)
├── app.py                                    # Streamlit web application (root for Cloud deploy)
├── pytest.ini                                # Pytest configuration
├── requirements.txt                          # Pinned app dependencies
├── requirements-dev.txt                      # Adds test, training and notebook tools
├── PROJECT_EXPLANATION.md                    # Beginner-friendly guide & interview Q&A
├── README.md
├── .gitignore
└── LICENSE
```

---

## 5. Installation & Local Execution

From the extracted project directory, create an environment with Python 3.12. On Windows PowerShell, run

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

On macOS or Linux, run

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

The app uses the included fitted pipeline and reports. The scikit-learn and XGBoost pins match the versions in the saved model. Linux x86-64 uses the CPU-only XGBoost wheel.

For development, activate the environment and run `python -m pip install -r requirements-dev.txt`. Run `python -m pytest -q` for the supplied tests. Open the notebook in VS Code using this environment as its kernel and the notebook directory as its working directory. To regenerate artifacts intentionally, use `python -m src.eda` and `python -m src.train` locally. Training writes a new model and evaluation reports.

---

## 6. Actual Model Evaluation Results

### Validation Set Comparison (2,000 rows, 68 failures — Threshold = 0.50)

| Model | Accuracy | Precision | Recall | F1-Score | F2-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (SMOTE)** | **0.9630** | **0.4732** | **0.7794** | **0.5889** | **0.6901** | **0.9709** | **0.7590** |
| XGBoost (Class-Weighted) | 0.9710 | 0.5595 | 0.6912 | 0.6184 | 0.6601 | 0.9719 | 0.7272 |
| Random Forest (Class-Weighted) | 0.9750 | 0.8214 | 0.3382 | 0.4792 | 0.3833 | 0.9604 | 0.6764 |
| Random Forest (SMOTE) | 0.9640 | 0.4800 | 0.7059 | 0.5714 | 0.6452 | 0.9595 | 0.6360 |
| Decision Tree (Class-Weighted) | 0.9390 | 0.3269 | 0.7500 | 0.4554 | 0.5958 | 0.8599 | 0.4728 |
| Decision Tree (SMOTE) | 0.9480 | 0.3636 | 0.7059 | 0.4800 | 0.5941 | 0.9138 | 0.4372 |
| Logistic Regression (SMOTE) | 0.8315 | 0.1432 | 0.7941 | 0.2427 | 0.4160 | 0.8754 | 0.3684 |
| Logistic Regression (Class-Weighted) | 0.8255 | 0.1425 | 0.8235 | 0.2430 | 0.4211 | 0.8788 | 0.3680 |
| Baseline (Dummy Most Frequent) | 0.9660 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0340 |

- **Selected Model:** `XGBoost (SMOTE)` (highest validation PR-AUC = `0.7590`).
- **Validation Threshold Tuning:** Swept `0.10–0.90` on validation probabilities to maximize F2-score with Precision $\ge 0.50$, yielding **`0.66`**.

### Untouched Held-Out Test Set Performance (`XGBoost (SMOTE)`, 2,000 rows, 68 failures)

| Metric | Default Threshold (`0.50`) | Tuned Threshold (`0.66`) |
| :--- | :---: | :---: |
| **Accuracy** | 0.9695 | **0.9785** |
| **Precision (Failure)** | 0.5340 | **0.6543** |
| **Recall (Failure)** | 0.8088 | **0.7794** |
| **F1-Score** | 0.6433 | **0.7114** |
| **F2-Score** | 0.7333 | **0.7507** |
| **ROC-AUC** | 0.9740 | **0.9740** |
| **PR-AUC** | 0.8129 | **0.8129** |
| **Confusion Matrix (TN / FP / FN / TP)** | 1884 / 48 / 13 / 55 | **1904 / 28 / 15 / 53** |

### Global SHAP Feature Importance (`XGBoost (SMOTE)`)
1. `Torque [Nm]` (`0.0487`)
2. `Air temperature [K]` (`0.0414`)
3. `Tool wear [min]` (`0.0365`)
4. `Rotational speed [rpm]` (`0.0318`)
5. `Process temperature [K]` (`0.0192`)
6. `Type` one-hot indicators (`~0.0037` each)

---

## 7. Visualizations & Streamlit Application Preview

The Streamlit app (**Predictive Maintenance – Machine Health Monitoring System**) includes 5 views:
1. **Home Dashboard:** Historical dataset statistics, class imbalance overview, selected model KPIs, and EDA plots.
2. **Single Machine Prediction:** Interactive sensor form with Normal/High-Risk presets, probability estimate, documented risk tier (`Low`, `Moderate`, `High`, `Critical`), suggested action, and live local SHAP chart.
3. **Bulk CSV Prediction:** Sample CSV template download, schema/range validation, batch prediction summary charts, and downloadable results CSV.
4. **Model Performance Dashboard:** Validation comparison table, threshold tuning curve, confusion matrix, ROC curve, and Precision-Recall curve.
5. **Explainability Dashboard:** Global SHAP ranking, beeswarm summary plot, and individual test-set case attributions.

### Generated Figures Included in Repository
- ![Target Distribution](reports/figures/eda_target_distribution.png)
- ![Model Comparison](reports/figures/model_comparison_bar.png)
- ![Test Confusion Matrix](reports/figures/best_model_confusion_matrix.png)
- ![Test ROC and PR Curves](reports/figures/best_model_roc_pr_curves.png)
- ![SHAP Global Importance](reports/figures/shap_global_importance.png)

*(Tip: After deploying on Streamlit Community Cloud, you can capture live UI screenshots and add them to this section.)*

---

## 8. Limitations & Future Improvements

### Limitations
- **Synthetic Dataset:** AI4I 2020 is simulated; high benchmark scores do not prove reliability on real industrial equipment.
- **Estimates Only:** Predictions indicate statistical risk patterns learned from data and do not guarantee failure or normal operation.
- **No Temporal Windowing:** Each row is treated independently rather than as a time-series sensor stream.
- **Explainability Caveat:** SHAP values explain model feature attributions, not physical root-cause proof.

### Future Improvements
- Engineer physics-informed features inside the pipeline (e.g., `Process temperature - Air temperature`, `Torque * Rotational speed`, `Torque * Tool wear`) and evaluate with nested cross-validation.
- Add probability calibration (`CalibratedClassifierCV`) after SMOTE to align raw probabilities with true failure prevalence.
- Integrate time-series sensor streams, drift monitoring, and real factory validation with maintenance engineers.

---

## 9. Step-by-Step GitHub & Streamlit Community Cloud Deployment

### Push to GitHub
Put the extracted files in the repository root so that `app.py`, `requirements.txt`, `.streamlit/`, `src/`, `models/`, `data/`, and `reports/` are alongside one another. Run the following commands from this directory for a new repository.

```bash
git init
git add .
git commit -m "Initial commit: Predictive Maintenance ML pipeline and Streamlit app"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

### Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with your GitHub account.
2. Click **Create app**.
3. Select your repository (`<your-username>/<your-repo-name>`), branch (`main`), and main file path: **`app.py`**.
4. Open **Advanced settings**, select **Python 3.12**, and save.
5. Click **Deploy** — because `models/best_model.pkl`, `data/ai4i2020.csv`, and `reports/` use relative paths and are tracked in the repo, the app will boot directly without any local machine dependencies.

---

## 10. License

This project's source code is released under the [MIT License](LICENSE). Dataset attribution belongs to the UCI Machine Learning Repository (AI4I 2020 Predictive Maintenance Dataset).
