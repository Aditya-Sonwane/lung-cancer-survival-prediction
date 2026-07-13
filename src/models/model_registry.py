from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


@dataclass
class ModelSpec:
    name: str
    search_type: str
    use_scaled_features: bool
    param_space: dict
    build_estimator: Callable[[float, dict], Any]
    supports_early_stopping: bool = False
    get_fit_params: Optional[Callable] = None


def _pos_weight(y_train: np.ndarray) -> float:
    n_pos = max(int((y_train == 1).sum()), 1)
    n_neg = int((y_train == 0).sum())
    return n_neg / n_pos


def _build_logistic_regression(pos_weight: float, cfg: dict, random_state: int):
    return LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=random_state,
    )


def _build_random_forest(pos_weight: float, cfg: dict, random_state: int):
    return RandomForestClassifier(
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )


def _build_xgboost(pos_weight: float, cfg: dict, random_state: int):
    return XGBClassifier(
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
        tree_method="hist",
        scale_pos_weight=pos_weight,
        early_stopping_rounds=cfg["early_stopping"]["rounds"],
    )


def _xgboost_fit_params(X_val, y_val, rounds):
    return {
        "eval_set": [(X_val, y_val)],
        "verbose": False,
    }


def _build_lightgbm(pos_weight: float, cfg: dict, random_state: int):
    return LGBMClassifier(
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
        is_unbalance=True,
    )


def _lightgbm_fit_params(X_val, y_val, rounds):
    import lightgbm as lgb

    return {
        "eval_set": [(X_val, y_val)],
        "callbacks": [
            lgb.early_stopping(
                stopping_rounds=rounds,
                verbose=False,
            )
        ],
    }


def _build_catboost(pos_weight: float, cfg: dict, random_state: int):
    return CatBoostClassifier(
        verbose=0,
        random_state=random_state,
        auto_class_weights="Balanced",
    )


def _catboost_fit_params(X_val, y_val, rounds):
    return {
        "eval_set": (X_val, y_val),
        "early_stopping_rounds": rounds,
        "verbose": False,
    }


def build_registry(cfg: dict, random_state: int) -> dict:
    models_cfg = cfg["models"]
    registry = {}

    if models_cfg["logistic_regression"]["enabled"]:
        m = models_cfg["logistic_regression"]
        registry["logistic_regression"] = ModelSpec(
            name="logistic_regression",
            search_type=m["search_type"],
            use_scaled_features=m["use_scaled_features"],
            param_space=m["params"],
            build_estimator=lambda pw, c, rs=random_state: _build_logistic_regression(
                pw, c, rs
            ),
        )

    if models_cfg["random_forest"]["enabled"]:
        m = models_cfg["random_forest"]
        registry["random_forest"] = ModelSpec(
            name="random_forest",
            search_type=m["search_type"],
            use_scaled_features=m["use_scaled_features"],
            param_space=m["params"],
            build_estimator=lambda pw, c, rs=random_state: _build_random_forest(
                pw, c, rs
            ),
        )

    if models_cfg["xgboost"]["enabled"]:
        m = models_cfg["xgboost"]
        registry["xgboost"] = ModelSpec(
            name="xgboost",
            search_type=m["search_type"],
            use_scaled_features=m["use_scaled_features"],
            param_space=m["params"],
            build_estimator=lambda pw, c, rs=random_state: _build_xgboost(
                pw, c, rs
            ),
            supports_early_stopping=m.get("supports_early_stopping", False),
            get_fit_params=_xgboost_fit_params,
        )

    if models_cfg["lightgbm"]["enabled"]:
        m = models_cfg["lightgbm"]
        registry["lightgbm"] = ModelSpec(
            name="lightgbm",
            search_type=m["search_type"],
            use_scaled_features=m["use_scaled_features"],
            param_space=m["params"],
            build_estimator=lambda pw, c, rs=random_state: _build_lightgbm(
                pw, c, rs
            ),
            supports_early_stopping=m.get("supports_early_stopping", False),
            get_fit_params=_lightgbm_fit_params,
        )

    if models_cfg["catboost"]["enabled"]:
        m = models_cfg["catboost"]
        registry["catboost"] = ModelSpec(
            name="catboost",
            search_type=m["search_type"],
            use_scaled_features=m["use_scaled_features"],
            param_space=m["params"],
            build_estimator=lambda pw, c, rs=random_state: _build_catboost(
                pw, c, rs
            ),
            supports_early_stopping=m.get("supports_early_stopping", False),
            get_fit_params=_catboost_fit_params,
        )

    return registry