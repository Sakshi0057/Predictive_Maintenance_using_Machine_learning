# Predictive Maintenance Project Explanation & Interview Guide

Welcome! This guide explains every part of the **Predictive Maintenance – Industrial Machine Failure Prediction** project in plain, beginner-friendly language, along with real numbers from our trained pipeline and common technical interview questions and answers.

---

## 1. What Problem Are We Solving?

In a factory, unexpected machine breakdowns halt production, delay orders, and create expensive emergency repairs. **Predictive Maintenance** uses machine operating and sensor readings (temperature, speed, torque, tool wear, machine quality type) to estimate **before a breakdown happens** whether a machine is operating normally (`0`) or likely to fail (`1`).

This is a **Supervised Binary Classification** problem:
- **Supervised:** The dataset includes historical ground-truth labels (`Machine failure = 0` or `1`).
- **Binary Classification:** There are two target outcomes: `0` (Normal Operation) and `1` (Machine Failure).

> **Important Prototype Caveat:** The AI4I 2020 dataset is **synthetic** (simulated to resemble industrial milling/cutting behavior), not live sensor data from a real factory. Therefore, this project is a prototype and educational/portfolio demonstration, not a validated production safety system.

---

## 2. Purpose of Each Major File

| File / Folder | Purpose |
| :--- | :--- |
| `data/ai4i2020.csv` | The raw AI4I 2020 Predictive Maintenance dataset (10,000 rows, 14 columns). |
| `notebooks/EDA_and_Model_Development.ipynb` | Interactive Jupyter notebook showing step-by-step data inspection, visualizations, splitting, model comparison, threshold tuning, and SHAP explainability. |
| `src/preprocessing.py` | Loads data, drops ID and leakage columns (`UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`), builds the stratified 60/20/20 split, creates the reusable `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`), and validates single/batch inputs. |
| `src/eda.py` | Computes dataset summary statistics (`reports/eda_summary.json`) and generates EDA charts in `reports/figures/`. |
| `src/train.py` | Trains 9 candidate pipelines (1 baseline + 4 algorithms × 2 imbalance strategies), compares them on the validation set, tunes the decision threshold on validation only, evaluates the winning pipeline once on the untouched test set, computes SHAP artifacts, and saves `models/best_model.pkl`. |
| `src/evaluate.py` | Computes metrics (Accuracy, Precision, Recall, F1, F2, ROC-AUC, PR-AUC), sweeps validation thresholds, plots confusion matrix/ROC/PR curves, and builds SHAP global and local explanations. |
| `src/predict.py` | Loads `models/best_model.pkl` and the tuned threshold (`0.66`), validates incoming readings, classifies risk (`Low`, `Moderate`, `High`, `Critical`), suggests maintenance actions, and computes live SHAP contributions. |
| `models/best_model.pkl` | Saved complete preprocessing + SMOTE + `XGBClassifier` pipeline exported via `joblib`. |
| `reports/model_comparison.csv` | Validation metrics table comparing all 9 candidate models. |
| `reports/evaluation_metrics.json` | Full record of data split sizes, tuned threshold (`0.66`), validation scores, untouched test scores, and curve points. |
| `reports/shap_values_summary.json` | Global SHAP feature rankings and sample local explanations. |
| `app.py` | The interactive **Streamlit** web application with 5 dashboards: Home, Single Machine Prediction, Bulk CSV Prediction, Model Performance, and Explainability. |
| `tests/test_prediction.py` | Automated `pytest` suite verifying leakage exclusion, split integrity, input validation, model loading, single/batch predictions, and SHAP output. |

---

## 3. Target Leakage & Why Certain Columns Are Excluded

If you give a model columns that directly reveal the answer after a failure occurs, it will look artificially "perfect" in testing and fail completely on new machines. In `ai4i2020.csv`:
- **`UDI` and `Product ID`** are identifiers, not physical sensor measurements.
- **`TWF`, `HDF`, `PWF`, `OSF`, `RNF`** are specific failure-mode indicator flags (Tool Wear Failure, Heat Dissipation Failure, Power Failure, Overstrain Failure, Random Failure). Almost whenever one of these is `1`, `Machine failure` is `1`. Including them as inputs would be **target leakage**, because in real life you do not know the failure-mode label before predicting whether the machine failed!

So our model uses **only the 6 legitimate operating inputs**:
1. `Type` (`L`, `M`, `H` — machine/product quality variant)
2. `Air temperature [K]`
3. `Process temperature [K]`
4. `Rotational speed [rpm]`
5. `Torque [Nm]`
6. `Tool wear [min]`

---

## 4. Class Imbalance & SMOTE (Explained Simply)

Out of **10,000 records**:
- **9,661 (96.61%)** are Normal (`0`).
- **339 (3.39%)** are Machine Failures (`1`).

That is a **28.5 : 1 imbalance**. If a naive model simply guesses "Normal (`0`)" every single time (like our `DummyClassifier` baseline), it gets **96.6% accuracy**—yet it catches **0% of actual failures (Recall = 0.0)**!

To teach models to recognize rare failures, we compared two standard strategies:
1. **Class Weighting (`class_weight="balanced"` or `scale_pos_weight`):** Penalizes mistakes on the rare failure class ~28.5× more heavily during training so the model pays closer attention to failures.
2. **SMOTE (Synthetic Minority Over-sampling Technique):** Creates synthetic failure training examples by interpolating between nearest-neighbor failure points in feature space.

### Golden Rule: Split BEFORE SMOTE & Preprocessing!
We split the dataset first into **Train (6,000)** / **Validation (2,000)** / **Test (2,000)** using **stratified splitting** (keeping ~3.39% failures in every split):
- Preprocessing (`StandardScaler`, `OneHotEncoder`) is fitted **only on the training set**.
- **SMOTE is applied only inside the training pipeline** (`imblearn.pipeline.Pipeline`), never on validation or test data.
- At prediction time, `imblearn`'s pipeline automatically skips the SMOTE step and runs only `preprocessor -> classifier`!
- If you applied SMOTE before splitting, near-duplicate synthetic points would leak across train and test sets and give fake, inflated scores.

---

## 5. Why Each Algorithm Was Used

1. **Dummy Classifier (Baseline):** Always predicts the majority class (`0`). Establishes the minimum bar and proves why Accuracy is misleading on rare events.
2. **Logistic Regression:** A fast, interpretable linear model. Good baseline, though it struggles with curved or interaction boundaries (e.g., high torque *and* low speed).
   - Validation PR-AUC: `0.3684` (SMOTE), `0.3680` (Class-Weighted).
3. **Decision Tree:** Learns simple `if-then` rules that capture non-linear thresholds, though a single tree can overfit or have coarser probability estimates.
   - Validation PR-AUC: `0.4728` (Class-Weighted), `0.4372` (SMOTE).
4. **Random Forest:** An ensemble of 300 independent decision trees trained on bootstrap samples, averaging their votes to reduce overfitting.
   - Validation PR-AUC: `0.6764` (Class-Weighted), `0.6360` (SMOTE).
5. **XGBoost (Extreme Gradient Boosting):** Builds trees sequentially where each new tree focuses on correcting the errors of the previous trees. Excels at capturing subtle sensor interactions like `(Process temp - Air temp)` or `Torque × Speed` on tabular data.
   - Validation PR-AUC: **`0.7590` (SMOTE)** — highest overall — and `0.7272` (Class-Weighted).

---

## 6. How to Interpret Evaluation Results (And Why Recall Matters)

| Metric | Plain-Language Meaning | Why It Matters Here |
| :--- | :--- | :--- |
| **Accuracy** | % of all predictions that were right. | Misleading when 96.6% of rows are Normal. |
| **Precision (Failure)** | Of all machines we flagged as failing, how many actually failed? | Avoids wasting technician time on too many false alarms. |
| **Recall (Failure)** | Of all actual failures, how many did we catch? | **Critical:** missing a real failure (`False Negative`) can cause unexpected downtime or equipment damage. |
| **F1-Score** | Harmonic mean balancing Precision and Recall equally. | Summarizes single-threshold balance. |
| **F2-Score** | Weights Recall **2× higher** than Precision. | Aligns with maintenance where missed failures cost more than inspections. |
| **ROC-AUC** | Probability ranking ability across thresholds (`0.5` = random, `1.0` = perfect). | Can look optimistic when negatives vastly outnumber positives. |
| **PR-AUC** | Area under Precision-Recall curve for the rare failure class. | **Best ranking metric for imbalanced datasets.** |

### Threshold Tuning & Our Final Test Numbers
By default, classifiers predict Failure (`1`) when probability $\ge 0.50$. On the **validation set only**, we swept thresholds `0.10` to `0.90` to maximize **F2-score** while keeping **Precision $\ge 0.50$**, selecting **`0.66`**.

Then we evaluated **`XGBoost (SMOTE)`** **once** on the untouched **held-out test set (2,000 machines, 68 failures)**:
- **Accuracy:** `97.85%` (`0.9785`)
- **Precision (Failure):** `65.43%` (`0.6543`) — out of `81` alerts (`53 TP + 28 FP`), `53` were real failures.
- **Recall (Failure):** `77.94%` (`0.7794`) — caught `53` out of `68` real failures (`15 FN` missed).
- **F1-Score:** `0.7114` | **F2-Score:** `0.7507`
- **ROC-AUC:** `0.9740` | **PR-AUC:** `0.8129`
- **Confusion Matrix:** `TN = 1,904`, `FP = 28`, `FN = 15`, `TP = 53`.

---

## 7. How Predictions, Probabilities, Risk Tiers, and Streamlit Work

1. When you enter readings in Streamlit (or upload a CSV), `validate_input_dataframe` checks that all 6 columns exist, `Type` is `L`/`M`/`H`, and sensor values are numeric and within physical bounds.
2. Streamlit calls `models/best_model.pkl` (`predict_proba`). Because `best_model.pkl` is a complete pipeline, it automatically applies the exact `StandardScaler` and `OneHotEncoder` learned during training—with zero training-serving skew!
3. The model outputs an estimated failure probability $p \in [0, 1]$.
4. We compare $p$ against our documented tuned threshold ($T = 0.66$):
   - **Low Risk:** $p < 0.33$ (Normal Operation)
   - **Moderate Risk:** $0.33 \le p < 0.66$ (Normal Operation, watch closely)
   - **High Risk:** $0.66 \le p < 0.83$ (Machine Failure flagged — schedule inspection)
   - **Critical Risk:** $p \ge 0.83$ (Machine Failure flagged — prioritize immediate inspection)
5. **SHAP Explainability:** Using `shap.PermutationExplainer` on the predicted failure probability, we quantify how much each sensor pushed that specific prediction up or down relative to the dataset baseline (`0.0651`). Globally, **Torque [Nm]**, **Air temperature [K]**, **Tool wear [min]**, and **Rotational speed [rpm]** have the largest influence. *(Remember: SHAP explains model associations, not physical proof of causation.)*

---

## 8. Common Technical Interview Questions & Answers

**Q1. Why didn't you use Accuracy as your main evaluation metric?**  
*Answer:* The AI4I 2020 dataset has only 3.39% failures (96.61% normal). A Dummy classifier that predicts "Normal" for every machine gets 96.6% accuracy while catching 0% of failures. Instead, I prioritized **PR-AUC**, **Failure Recall**, **Precision**, **F1/F2-score**, and the **Confusion Matrix**.

**Q2. How did you prevent data leakage in this project?**  
*Answer:* Two ways: (1) Feature-level leakage: I dropped `UDI`, `Product ID`, and the 5 post-hoc failure mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) because they directly encode the failure outcome. (2) Split-level leakage: I performed a stratified 60/20/20 train/val/test split *before* fitting any scalers, encoders, or SMOTE, and tuned the decision threshold strictly on validation data so the test set stayed completely untouched until final evaluation.

**Q3. Why did you apply SMOTE inside an `imblearn` pipeline instead of before `train_test_split`?**  
*Answer:* Applying SMOTE before splitting creates synthetic minority points using nearest neighbors across the whole dataset, leaking test-set geometry into training and inflating metrics artificially. Putting `SMOTE` inside `imblearn.pipeline.Pipeline` ensures oversampling happens only on training data during `.fit()`, and is automatically skipped during `.predict()` / `.predict_proba()`.

**Q4. Why did `XGBoost (SMOTE)` outperform Logistic Regression?**  
*Answer:* In industrial machines, failures often arise from non-linear feature interactions—for example, high torque combined with high tool wear (overstrain), high torque × rotational speed (power limit), or a narrow gap between process and air temperature at low RPM (heat dissipation). Logistic Regression fits a single linear hyperplane (validation PR-AUC `0.368`), whereas XGBoost builds boosted decision trees that naturally model multi-feature thresholds and interactions (validation PR-AUC `0.759`, test PR-AUC `0.813`).

**Q5. How did you choose the `0.66` decision threshold instead of `0.50`?**  
*Answer:* Because SMOTE balances the training class ratio to 50/50, raw predicted probabilities shift upward compared to the real 3.39% failure rate. At default `0.50` on validation, `XGBoost (SMOTE)` had `0.473` precision (too many false alarms). Sweeping thresholds `0.10–0.90` on validation to maximize F2-score with precision $\ge 0.50$ chose `0.66`, which improved test precision from `0.534` to `0.654` and F1 from `0.643` to `0.711` while keeping high recall (`0.779`).

**Q6. What are the main limitations of this system?**  
*Answer:* First, AI4I 2020 is synthetic, so metrics do not prove performance on real factory machines. Second, predictions are statistical estimates, not guarantees. Third, real factory deployment would require live sensor ingestion, drift monitoring, calibration on real maintenance logs, and human engineer oversight.
