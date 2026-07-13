import sys
import json
import time
import argparse
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import joblib
import yaml
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.config import (
    PROCESSED_TRAIN_PATH, PROCESSED_TEST_PATH,
    PREPROCESSOR_PATH as LEGACY_PREPROCESSOR_PATH,
    BEST_MODEL_PATH as LEGACY_BEST_MODEL_PATH,
    MODEL_METADATA_PATH as LEGACY_MODEL_METADATA_PATH,
    FEATURE_NAMES_PATH as LEGACY_FEATURE_NAMES_PATH,
)
from src.features.build_features import (
    get_feature_frame, get_output_feature_names, ALL_NUMERIC, ALL_CATEGORICAL,
)
from src.models.model_registry import build_registry, _pos_weight
from src.models.evaluate import (
    evaluate_model, plot_confusion_matrix, plot_roc_curves, plot_model_comparison_bar,
    save_results_csv, save_feature_importance,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = ROOT_DIR / "config.yaml"
DATE_COLS = ["diagnosis_date", "end_treatment_date"]


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_processed():
    train_df = pd.read_csv(PROCESSED_TRAIN_PATH, parse_dates=DATE_COLS)
    test_df = pd.read_csv(PROCESSED_TEST_PATH, parse_dates=DATE_COLS)
    return train_df, test_df


def build_preprocessor(scale: bool) -> ColumnTransformer:
    """
    scale=True  -> impute + StandardScaler + one-hot   (Logistic Regression)
    scale=False -> impute + one-hot only                (tree/boosting models)
    """
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline, ALL_NUMERIC),
        ("cat", categorical_pipeline, ALL_CATEGORICAL),
    ])


def get_search_cv(spec, cfg: dict, estimator):
    cv_folds = cfg["cv"]["folds"]
    scoring = cfg["cv"]["scoring"]
    random_state = cfg["random_state"]

    if spec.search_type == "grid":
        return GridSearchCV(
            estimator=estimator, param_grid=spec.param_space,
            scoring=scoring, cv=cv_folds, n_jobs=-1, verbose=0, refit=True,
        )
    return RandomizedSearchCV(
        estimator=estimator, param_distributions=spec.param_space,
        n_iter=cfg["search"]["randomized_n_iter"], scoring=scoring, cv=cv_folds,
        n_jobs=-1, random_state=random_state, verbose=0, refit=True,
    )


def train_all_models(fast_mode: bool = False, config_path: Path = CONFIG_PATH):
    cfg = load_config(config_path)
    random_state = cfg["random_state"]
    out_cfg = cfg["output"]
    models_dir = ROOT_DIR / out_cfg["models_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)

    train_full_df, test_df = load_processed()
    train_df, val_df = train_test_split(
        train_full_df, test_size=cfg["split"]["val_size"],
        random_state=random_state, stratify=train_full_df["target"],
    )
    logger.info(
        f"Split sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )

    y_train = train_df["target"].values
    y_val = val_df["target"].values
    y_test = test_df["target"].values

    X_train_raw = get_feature_frame(train_df)
    X_val_raw = get_feature_frame(val_df)
    X_test_raw = get_feature_frame(test_df)

    logger.info("Fitting preprocessors (scaled + unscaled)...")
    preprocessor_scaled = build_preprocessor(scale=True)
    preprocessor_unscaled = build_preprocessor(scale=False)

    X_train_scaled = preprocessor_scaled.fit_transform(X_train_raw)
    X_val_scaled = preprocessor_scaled.transform(X_val_raw)
    X_test_scaled = preprocessor_scaled.transform(X_test_raw)

    X_train_unscaled = preprocessor_unscaled.fit_transform(X_train_raw)
    X_val_unscaled = preprocessor_unscaled.transform(X_val_raw)
    X_test_unscaled = preprocessor_unscaled.transform(X_test_raw)

    feature_names = get_output_feature_names(preprocessor_unscaled)

    joblib.dump(preprocessor_scaled, ROOT_DIR / out_cfg["preprocessor_scaled_path"])
    joblib.dump(preprocessor_unscaled, ROOT_DIR / out_cfg["preprocessor_unscaled_path"])
    (ROOT_DIR / out_cfg["feature_names_path"]).write_text(json.dumps(feature_names))
    logger.info(f"Preprocessors saved ({len(feature_names)} features).")

    pos_weight = _pos_weight(y_train)
    logger.info(f"Class balance -> neg/pos (scale_pos_weight): {pos_weight:.3f}")

    registry = build_registry(cfg, random_state)
    if fast_mode:
        for spec in registry.values():
            spec.param_space = {p: vals[:1] for p, vals in spec.param_space.items()}

    results = {}
    fitted_estimators = {}

    for name, spec in registry.items():
        logger.info(f"===== Training {name} =====")
        t0 = time.time()

        X_tr, X_v, X_te = (
            (X_train_scaled, X_val_scaled, X_test_scaled) if spec.use_scaled_features
            else (X_train_unscaled, X_val_unscaled, X_test_unscaled)
        )

        estimator = spec.build_estimator(pos_weight, cfg)
        search = get_search_cv(spec, cfg, estimator)

        fit_kwargs = {}
        if spec.supports_early_stopping and spec.get_fit_params is not None:
            fit_kwargs = spec.get_fit_params(X_v, y_val, cfg["early_stopping"]["rounds"])

        search.fit(X_tr, y_train, **fit_kwargs)
        best_est = search.best_estimator_
        elapsed = time.time() - t0

        metrics = evaluate_model(best_est, X_te, y_test)
        metrics["train_time_sec"] = round(elapsed, 2)
        metrics["cv_best_score"] = float(search.best_score_)
        metrics["best_params"] = search.best_params_

        logger.info(
            f"{name}: ROC-AUC={metrics['roc_auc']:.4f} F1={metrics['f1']:.4f} "
            f"Acc={metrics['accuracy']:.4f} CV-best={search.best_score_:.4f} ({elapsed:.1f}s)"
        )
        results[name] = metrics
        fitted_estimators[name] = best_est

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = fitted_estimators[best_name]
    logger.info(f"BEST MODEL: {best_name} (Test ROC-AUC={results[best_name]['roc_auc']:.4f})")

    joblib.dump(best_model, ROOT_DIR / out_cfg["best_model_path"])

    results_df = save_results_csv(results, ROOT_DIR / out_cfg["results_csv"])
    logger.info(f"Comparison table saved -> {out_cfg['results_csv']}")

    fi_df = save_feature_importance(best_model, feature_names, ROOT_DIR / out_cfg["feature_importance_path"])
    logger.info(f"Feature importance saved -> {out_cfg['feature_importance_path']} (top: {fi_df.iloc[0]['feature']})")

    metadata = {
        "best_model_name": best_name,
        "best_model_uses_scaled_features": registry[best_name].use_scaled_features,
        "metrics": {k: {kk: vv for kk, vv in v.items()} for k, v in results.items()},
        "feature_count": len(feature_names),
        "trained_at": pd.Timestamp.now().isoformat(),
        "class_balance_pos_weight": pos_weight,
        "config_used": cfg,
    }
    (ROOT_DIR / out_cfg["metadata_json"]).write_text(json.dumps(metadata, indent=2, default=str))
    logger.info(f"Metadata saved -> {out_cfg['metadata_json']}")

    best_preprocessor = preprocessor_scaled if registry[best_name].use_scaled_features else preprocessor_unscaled
    joblib.dump(best_preprocessor, LEGACY_PREPROCESSOR_PATH)
    joblib.dump(best_model, LEGACY_BEST_MODEL_PATH)
    LEGACY_FEATURE_NAMES_PATH.write_text(json.dumps(feature_names))
    legacy_metadata = {
        "best_model_name": best_name,
        "metrics": results,
        "feature_count": len(feature_names),
        "trained_at": metadata["trained_at"],
        "used_smote": False,
    }
    LEGACY_MODEL_METADATA_PATH.write_text(json.dumps(legacy_metadata, indent=2, default=str))
    logger.info("Legacy single-file artifacts refreshed for predict.py / API compatibility.")

    logger.info("Generating evaluation plots...")
    scaled_by_model = {
        name: (X_test_scaled if registry[name].use_scaled_features else X_test_unscaled)
        for name in fitted_estimators
    }

    _plot_roc_curves_mixed(fitted_estimators, scaled_by_model, y_test)
    plot_model_comparison_bar(results)
    best_X_test = X_test_scaled if registry[best_name].use_scaled_features else X_test_unscaled
    best_pred = best_model.predict(best_X_test)
    plot_confusion_matrix(y_test, best_pred, best_name)
    logger.info("Evaluation plots saved to docs/images/")

    return best_name, results, fitted_estimators


def _plot_roc_curves_mixed(fitted_estimators: dict, X_test_by_model: dict, y_test):

    from src.models.evaluate import IMG_DIR
    from sklearn.metrics import roc_curve, roc_auc_score
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 5))
    for name, model in fitted_estimators.items():
        X_te = X_test_by_model[name]
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_te)[:, 1]
        else:
            y_proba = model.decision_function(X_te)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Model Comparison")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "roc_curves_comparison.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Fast/smoke-test mode (tiny search space)")
    parser.add_argument("--config", type=str, default=str(CONFIG_PATH))
    args = parser.parse_args()
    train_all_models(fast_mode=args.fast, config_path=Path(args.config))
