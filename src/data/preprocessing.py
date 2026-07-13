import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    RAW_DATA_PATH, PROCESSED_TRAIN_PATH, PROCESSED_TEST_PATH,
    TARGET_COL, TARGET_POSITIVE_LABEL, DATE_COLS, RANDOM_STATE, TEST_SIZE,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=DATE_COLS)
    logger.info(f"Loaded raw data: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Normalize string categoricals (strip / lowercase for robust matching)
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip().str.lower().replace({"nan": pd.NA})

    # Sanity filters on clinically implausible values
    df = df[(df["age"] >= 0) & (df["age"] <= 110)]
    df = df[(df["bmi"].isna()) | ((df["bmi"] >= 10) & (df["bmi"] <= 70))]
    df = df[(df["cholesterol_level"].isna()) | ((df["cholesterol_level"] >= 80) & (df["cholesterol_level"] <= 500))]

    # Drop exact duplicates
    before = len(df)
    df = df.drop_duplicates()
    logger.info(f"Dropped {before - len(df)} duplicate rows")

    # Target encoding
    df = df.dropna(subset=[TARGET_COL])
    df["target"] = (df[TARGET_COL] == TARGET_POSITIVE_LABEL).astype(int)

    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["target"]
    )
    logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def run_preprocessing():
    df = load_raw_data()
    df = clean_data(df)
    train_df, test_df = split_data(df)
    train_df.to_csv(PROCESSED_TRAIN_PATH, index=False)
    test_df.to_csv(PROCESSED_TEST_PATH, index=False)
    logger.info(f"Saved processed train/test splits to {PROCESSED_TRAIN_PATH.parent}")
    return train_df, test_df


if __name__ == "__main__":
    run_preprocessing()
