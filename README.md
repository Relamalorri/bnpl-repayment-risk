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

1. `01_preprocessing.ipynb` – clean, encode, stratified split
2. `02_xgboost.ipynb` – train and tune XGBoost
3. `03_xgb_analysis.ipynb` – feature importance, SHAP, errors
4. `04_logreg.ipynb` – train and tune Logistic Regression
5. `05_lr_analysis.ipynb` – coefficients, errors
6. `06_comparison.ipynb` – side-by-side comparison

## Reproducibility

`random_state=42` for the split, CV, SMOTE and both models. Versions pinned in `requirements.txt`. All reported numbers and figures are saved to `results/`.

## Contributions

| Member | Responsibility |
|--------|----------------|
| Relam AlOrri | Preprocessing and main XGBoost model (01, 02) |
| Aldana Felemban | XGBoost analysis (03) |
| Raghad Eskandarani | Main Logistic Regression model (04) |
| Jana Al-aseeri | Logistic Regression analysis (05) |
| All | Comparison and paper (06) |
