# Group Assignment: Responsible Data Science

## Project Overview

This project addresses the **WiDS Datathon 2020** challenge: predicting ICU patient hospital mortality using machine learning, with a focus on **algorithmic fairness** and responsible AI practices.

The core task is binary classification — predicting `hospital_death` (0 or 1) from 186 features describing ICU patient records (vital signs, medical history, lab values, etc.). Beyond raw accuracy, the project evaluates and mitigates demographic bias across age groups using the `fairlearn` library.

---

## Data

Download the following files according to the instructions provided by the lecturing team, then place both in a folder called `data/`:

- `training_v2.csv` — main training dataset (~106k ICU patient records)
- `WiDS_Datathon_2020_Dictionary.csv` — data dictionary describing all 186 features

---

## Steps

### 1. Data Preprocessing

- Dropped columns with more than 80% missing values
- Removed identifiers (`patient_id`, `hospital_id`, `encounter_id`, `icu_id`) and features prone to data leakage (APACHE scores, redundant body system columns)
- Imputed remaining missing values with column means
- Applied `VarianceThreshold` to remove constant/near-constant features
- One-hot encoded categorical features; MinMax-scaled numerical features
- Used a `ColumnTransformer` pipeline fit on training data and applied consistently to validation/test sets
- Train/val/test split: 80% train, 10% validation, 10% test

### 2. Class Imbalance Handling

The dataset is heavily imbalanced (few deaths relative to survivals). Two strategies were applied:
- **Oversampling**: minority class (hospital_death=1) was bootstrapped to balance the training set
- **Weighted loss**: PyTorch `CrossEntropyLoss` was configured with class weights [0.1, 100,000] to heavily penalize missed deaths

### 3. Models

**Neural Network (PyTorch) — primary model:**
- Architecture: `Input(184) → Linear(184→13) → Sigmoid → Linear(13→5) → Sigmoid → Linear(5→2)`
- Optimizer: SGD, learning rate 1e-5, batch size 64
- Trained for 5 epochs on GPU (CUDA)
- Achieved **~91.4% accuracy** on the test set
- Decision boundary threshold: 0.6762 (tunable for fairness-accuracy tradeoff)

**Other models explored:**
- Logistic Regression
- XGBoost (`XGBClassifier`)
- Random Forest
- MLP with grid search (cross-validation results saved in `cv_mlp.json` and `cv_rf.json`)

### 4. Fairness Analysis

- Sensitive attribute: **age**, binned into three groups (a, b, c)
- Metrics computed via `fairlearn`:
  - Demographic parity difference and ratio
  - Equalized odds difference and ratio
- The decision threshold can be adjusted to explore accuracy vs. fairness tradeoffs

### 5. Evaluation

- Confusion matrix (seaborn heatmap)
- Accuracy and recall scores
- Fairness metrics alongside predictive performance

### 6. Interpretability

- **LIME** (Local Interpretable Model-agnostic Explanations) for instance-level explanations
- **SHAP** (SHapley Additive exPlanations) for global feature importance

---

## Repository Structure

```
.
├── README.md
├── nn_working.ipynb              # Main notebook: preprocessing, model training, fairness evaluation
├── dataset_introduction.ipynb   # Exploratory data analysis
├── old.py                        # Archived/experimental code snippets
├── cv_mlp.json                   # Grid search cross-validation results for MLP
├── cv_rf.json                    # Cross-validation results for Random Forest
├── WiDSDatathonOverview.pdf
└── data/                         # Not tracked in git — must be downloaded separately
    ├── training_v2.csv
    └── WiDS_Datathon_2020_Dictionary.csv
```

---

## Technologies Used

| Category | Libraries |
|---|---|
| Data processing | pandas, numpy |
| Machine learning | scikit-learn, XGBoost |
| Deep learning | PyTorch |
| Fairness | fairlearn |
| Interpretability | LIME, SHAP |
| Visualization | matplotlib, seaborn, plotly |
