"""
make_dataset.py
----------------
Generates a realistic synthetic lung-cancer patient dataset that matches the
schema supplied in the project brief:

id, age, gender, country, diagnosis_date, cancer_stage, family_history,
smoking_status, bmi, cholesterol_level, hypertension, asthma, cirrhosis,
other_cancer, treatment_type, end_treatment_date, survived

The generator encodes plausible clinical relationships (stage, age, smoking,
comorbidities -> survival) so that downstream EDA / modeling is meaningful.

NOTE: This is SYNTHETIC data for engineering/demo purposes. Swap
`data/raw/lung_cancer_data.csv` with the real dataset and the rest of the
pipeline (preprocessing -> features -> training -> API) works unchanged, as
long as column names match.
"""
import numpy as np
import pandas as pd
from datetime import timedelta
import argparse

RNG_SEED = 42


def generate_dataset(n_samples: int = 25000, seed: int = RNG_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    countries = [
        "USA", "UK", "Germany", "France", "India", "China", "Brazil",
        "Canada", "Australia", "Japan", "South Africa", "Mexico", "Italy", "Spain",
    ]
    cancer_stages = ["Stage I", "Stage II", "Stage III", "Stage IV"]
    stage_probs = [0.22, 0.28, 0.28, 0.22]
    smoking_statuses = ["never smoked", "former smoker", "current smoker", "passive smoker"]
    smoking_probs = [0.30, 0.28, 0.27, 0.15]
    treatment_types = ["surgery", "chemotherapy", "radiation", "combined"]
    treatment_probs = [0.22, 0.30, 0.18, 0.30]

    ids = np.arange(1, n_samples + 1)
    age = rng.normal(64, 11, n_samples).clip(20, 95).round().astype(int)
    gender = rng.choice(["male", "female"], size=n_samples, p=[0.55, 0.45])
    country = rng.choice(countries, size=n_samples)
    cancer_stage = rng.choice(cancer_stages, size=n_samples, p=stage_probs)
    family_history = rng.choice(["yes", "no"], size=n_samples, p=[0.28, 0.72])
    smoking_status = rng.choice(smoking_statuses, size=n_samples, p=smoking_probs)
    bmi = rng.normal(26.5, 4.5, n_samples).clip(14, 48).round(1)
    cholesterol_level = rng.normal(210, 35, n_samples).clip(120, 340).round().astype(int)
    hypertension = rng.choice(["yes", "no"], size=n_samples, p=[0.38, 0.62])
    asthma = rng.choice(["yes", "no"], size=n_samples, p=[0.15, 0.85])
    cirrhosis = rng.choice(["yes", "no"], size=n_samples, p=[0.07, 0.93])
    other_cancer = rng.choice(["yes", "no"], size=n_samples, p=[0.10, 0.90])
    treatment_type = rng.choice(treatment_types, size=n_samples, p=treatment_probs)

    start = pd.Timestamp("2015-01-01")
    end = pd.Timestamp("2023-06-30")
    diag_days = rng.integers(0, (end - start).days, size=n_samples)
    diagnosis_date = start + pd.to_timedelta(diag_days, unit="D")

    treat_len_days = rng.integers(30, 720, size=n_samples)
    end_treatment_date = diagnosis_date + pd.to_timedelta(treat_len_days, unit="D")

    # --- Latent survival probability model (drives a plausible target) -----
    stage_risk = pd.Series(cancer_stage).map(
        {"Stage I": 0.05, "Stage II": 0.20, "Stage III": 0.45, "Stage IV": 0.75}
    ).values
    smoke_risk = pd.Series(smoking_status).map(
        {"never smoked": 0.0, "passive smoker": 0.05, "former smoker": 0.10, "current smoker": 0.20}
    ).values
    age_risk = (age - 50).clip(min=0) * 0.006
    bmi_risk = np.where((bmi < 18.5) | (bmi > 32), 0.05, 0.0)
    comorbid_risk = (
        (hypertension == "yes") * 0.03
        + (asthma == "yes") * 0.02
        + (cirrhosis == "yes") * 0.08
        + (other_cancer == "yes") * 0.10
        + (family_history == "yes") * 0.03
    )
    treatment_benefit = pd.Series(treatment_type).map(
        {"surgery": -0.10, "combined": -0.12, "chemotherapy": -0.04, "radiation": -0.03}
    ).values

    death_prob = (
        0.08 + stage_risk + smoke_risk + age_risk + bmi_risk + comorbid_risk + treatment_benefit
    )
    death_prob = np.clip(death_prob + rng.normal(0, 0.05, n_samples), 0.02, 0.97)
    died = rng.binomial(1, death_prob)
    survived = np.where(died == 1, "no", "yes")

    df = pd.DataFrame({
        "id": ids,
        "age": age,
        "gender": gender,
        "country": country,
        "diagnosis_date": diagnosis_date,
        "cancer_stage": cancer_stage,
        "family_history": family_history,
        "smoking_status": smoking_status,
        "bmi": bmi,
        "cholesterol_level": cholesterol_level,
        "hypertension": hypertension,
        "asthma": asthma,
        "cirrhosis": cirrhosis,
        "other_cancer": other_cancer,
        "treatment_type": treatment_type,
        "end_treatment_date": end_treatment_date,
        "survived": survived,
    })

    # Inject light, realistic missingness (as real clinical data would have)
    for col, frac in [("bmi", 0.02), ("cholesterol_level", 0.015), ("family_history", 0.01)]:
        mask = rng.random(n_samples) < frac
        df.loc[mask, col] = np.nan

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic lung cancer dataset")
    parser.add_argument("--n", type=int, default=25000, help="number of samples")
    parser.add_argument("--out", type=str, default="data/raw/lung_cancer_data.csv")
    args = parser.parse_args()

    df = generate_dataset(args.n)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df):,} rows to {args.out}")
    print(df["survived"].value_counts(normalize=True))
