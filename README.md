# Diabetes Prediction with LightGBM

Phase 3 classifies diabetes status from CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015 health indicators. The notebook loads the survey data, checks class balance and feature relationships, balances the classes with SMOTE, scales the features, and trains a LightGBM classifier.

## Results

Metrics below are the saved outputs from `Phase_3_LightGBM.ipynb`.

| Metric | Result |
| --- | --- |
| Held-out accuracy | 0.9187 |
| ROC AUC (predicted probabilities) | 0.9705 |
| 10-fold cross-validation accuracy | 0.9196 ± 0.0013 |

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| No diabetes (0) | 0.88 | 0.97 | 0.92 | 43,667 |
| Diabetes (1) | 0.97 | 0.86 | 0.91 | 43,667 |

The strongest LightGBM features in this run are BMI, Age, GenHlth, Income, and Education.

## Dataset

The notebook reads `diabetes_binary_health_indicators_BRFSS2015.csv` from this folder. The file is not stored in Git. Download it from the UCI repository and place it next to the notebook before running.

The cleaned table has 253,680 rows, 21 features, and no missing values. About 86.1% of respondents have no diabetes and 13.9% have diabetes (`Diabetes_binary`).

| Column | Role |
| --- | --- |
| `Diabetes_binary` | Target. 0 = no diabetes, 1 = diabetes |
| `HighBP`, `HighChol`, `CholCheck`, `BMI` | Clinical indicators |
| `Smoker`, `Stroke`, `HeartDiseaseorAttack`, `PhysActivity` | Health history and activity |
| `Fruits`, `Veggies`, `HvyAlcoholConsump` | Diet and alcohol |
| `AnyHealthcare`, `NoDocbcCost` | Healthcare access |
| `GenHlth`, `MentHlth`, `PhysHlth`, `DiffWalk` | Self-reported health |
| `Sex`, `Age`, `Education`, `Income` | Demographics |

> “CDC Diabetes Health Indicators - UCI Machine Learning Repository.” Accessed: Jan. 23, 2026. [Online]. Available: https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators.

## Pipeline

1. Load the CSV and inspect schema, missing values, and summary statistics.
2. Plot the target balance, feature distributions, outliers, and a correlation heatmap.
3. Separate features from `Diabetes_binary`.
4. Apply SMOTE (`random_state=42`) so both classes have 218,334 rows.
5. Scale features with `MinMaxScaler`.
6. Hold out 20% of the resampled data for testing (`stratify`, `random_state=42`).
7. Train LightGBM and evaluate accuracy, the classification report, ROC AUC, feature importance, and 10-fold cross-validation.

LightGBM settings used in the notebook:

| Parameter | Value |
| --- | --- |
| `num_leaves` | 20 |
| `max_depth` | -1 |
| `learning_rate` | 0.05 |
| `n_estimators` | 500 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `random_state` | 42 |

## Project layout

```text
.
├── Phase_3_LightGBM.ipynb
├── requirements.txt
└── README.md
```

## Setup

Python 3.12 is the version recorded in the notebook kernel.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS and Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Open `Phase_3_LightGBM.ipynb` and run the cells from top to bottom. The CSV must already be in this directory.
