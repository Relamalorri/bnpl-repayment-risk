# BNPL Repayment Risk: Logistic Regression vs XGBoost

**CPCS 433 – Artificial Intelligence Topics**

**Team:** Relam AlOrri · Aldana Felemban · Raghad Eskandarani · Jana Al-aseeri

**Problem:** Predict whether a Buy Now, Pay Later (BNPL) customer will miss a repayment, and compare Logistic Regression with XGBoost on the same data and metrics.

## Dataset

[Buy Now Pay Later (BNPL) Dataset – Kaggle](https://www.kaggle.com/datasets/bhanageviraj/buy-now-pay-later-bnpl-dataset). Place the CSV at `data/raw/bnpl_dataset.csv`.

## Structure

```
data/raw/          original Kaggle CSV
data/processed/    train.csv, test.csv
src/               shared .py modules (preprocessing, evaluation)
notebooks/         one notebook per task, pushed from Colab
results/figures/   plots
results/tables/    metric tables
```

## Setup

```bash
git clone https://github.com/Relamalorri/bnpl-repayment-risk.git
cd bnpl-repayment-risk
pip install -r requirements.txt
```

In Colab, start each notebook with:

```python
!git clone https://github.com/Relamalorri/bnpl-repayment-risk.git
%cd bnpl-repayment-risk
!pip install -q -r requirements.txt
import sys; sys.path.append('src')
```

Save your work with **File > Save a copy in GitHub**, choosing this repo, the `notebooks/` folder and a clear commit message.

## Run order

| # | Notebook | Owner | What it does | Colab |
|---|----------|-------|--------------|-------|
| 1 | `01_preprocessing.ipynb` | Relam | clean, encode, binary target, stratified 80/20 split | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Relamalorri/bnpl-repayment-risk/blob/main/notebooks/01_preprocessing.ipynb) |
| 2 | `02a_xgboost_model.ipynb` | Relam | XGBoost: 5-fold CV tuning, class weighting vs SMOTE, evaluation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Relamalorri/bnpl-repayment-risk/blob/main/notebooks/02a_xgboost_model.ipynb) |
| 3 | `02b_xgboost_analysis.ipynb` | Aldana | SHAP, feature importance, fairness, 3-class, failure cases | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Relamalorri/bnpl-repayment-risk/blob/main/notebooks/02b_xgboost_analysis.ipynb) |
| 4 | `03a_logreg_model.ipynb` | Raghad | Logistic Regression: tuning, class weighting vs SMOTE, evaluation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Relamalorri/bnpl-repayment-risk/blob/main/notebooks/03a_logreg_model.ipynb) |
| 5 | `03b_logreg_analysis.ipynb` | Jana | coefficients, fairness, 3-class, failure cases | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Relamalorri/bnpl-repayment-risk/blob/main/notebooks/03b_logreg_analysis.ipynb) |

All notebooks load `data/processed/train.csv` and `test.csv`. Never re-split. Drop both `Not_Paid_On_Time` and `Repayment_Status_3class` from the features.

## Best hyperparameters: XGBoost (02a)

Selected imbalance handling: **Class weighting** (`scale_pos_weight = 3.036`)

| Hyperparameter | Value |
|---|---|
| `subsample` | 0.8 |
| `n_estimators` | 100 |
| `max_depth` | 6 |
| `learning_rate` | 0.01 |

Tuned with RandomizedSearchCV (50 combinations, 5-fold stratified CV, scoring = PR-AUC, `random_state=42`). Other fixed settings: `tree_method="hist"`, `device="cuda"`, `eval_metric="logloss"`.

```python
BEST_PARAMS = {"subsample": 0.8, "n_estimators": 100, "max_depth": 6, "learning_rate": 0.01}
```

Test set (Class weighting): accuracy 0.602, precision 0.362, recall 0.791, F1 0.496, ROC-AUC 0.711, PR-AUC 0.448. Full table: `results/tables/xgb_results.csv`.

## Best hyperparameters: Logistic Regression (03a)

Selected imbalance handling: **Class weighting** (`class_weight = "balanced"`)

| Hyperparameter | Value |
|---|---|
| `C` | 0.001 |
| `penalty` | l2 |

Tuned with GridSearchCV (12 combinations per imbalance strategy, 5-fold stratified CV, scoring = PR-AUC, `random_state=42`). Class weighting and SMOTE were compared. Other fixed settings: `solver="liblinear"`, `max_iter=1000`. Numeric features are scaled using StandardScaler inside the pipeline.

```python
BEST_PARAMS = {"C": 0.001, "penalty": "l2"}
```

Decision threshold: **0.46888623795907414**, selected to maximize F1 using training-only out-of-fold predictions.

Test set (Class weighting, selected threshold): accuracy 0.608, precision 0.360, recall 0.753, F1 0.488, ROC-AUC 0.689, PR-AUC 0.388. Full table: `results/tables/logreg_results.csv`.

## Reproducibility

`random_state=42` for the split, CV, SMOTE and both models. Versions pinned in `requirements.txt`. All reported numbers and figures are saved to `results/`.

## Contributions

| Member | Responsibility |
|--------|----------------|
| Relam AlOrri | Preprocessing and main XGBoost model (01, 02a) |
| Aldana Felemban | XGBoost analysis (02b) |
| Raghad Eskandarani | Main Logistic Regression model (04) |
| Jana Al-aseeri | Logistic Regression analysis (05) |
| All | Comparison and paper (06) |
