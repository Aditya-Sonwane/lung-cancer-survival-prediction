# Exploratory Data Analysis Report

**Dataset shape:** 25,000 rows x 17 columns
**Overall survival rate:** 42.68%
**Class imbalance ratio (majority:minority):** 1.34 : 1

## Missing Values

|                   |   missing_count |   missing_pct |
|:------------------|----------------:|--------------:|
| family_history    |             252 |          1.01 |
| bmi               |             486 |          1.94 |
| cholesterol_level |             389 |          1.56 |

## Key Visualizations

![Target Distribution](images/target_distribution.png)
![Numeric Distributions](images/numeric_distributions.png)
![Survival by Categorical](images/survival_by_categorical.png)
![Correlation Heatmap](images/correlation_heatmap.png)
![Survival by Stage](images/survival_by_stage.png)

## Observations

- Survival rate declines monotonically from Stage I to Stage IV, confirming `cancer_stage` as the strongest expected predictor.
- `smoking_status` (current smoker) and comorbidities (`cirrhosis`, `other_cancer`) are associated with lower survival.
- Class imbalance is mild-to-moderate; handled via `class_weight='balanced'` and optionally SMOTE in the training pipeline.
- `age`, `bmi`, and `cholesterol_level` show approximately normal distributions with a small fraction of missing values requiring imputation.