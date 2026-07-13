import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report,
)

from src.config import DOCS_DIR

IMG_DIR = DOCS_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    return metrics


def plot_confusion_matrix(y_test, y_pred, model_name: str, out_path: Path = None):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Died", "Survived"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Died", "Survived"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    out_path = out_path or (IMG_DIR / f"confusion_matrix_{model_name}.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    return out_path


def plot_roc_curves(models: dict, X_test, y_test, out_path: Path = None):
    plt.figure(figsize=(6, 5))
    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = model.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Model Comparison")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    out_path = out_path or (IMG_DIR / "roc_curves_comparison.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    return out_path


def plot_model_comparison_bar(results: dict, out_path: Path = None):
    metrics_to_plot = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    names = list(results.keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.15
    x = np.arange(len(names))
    for i, m in enumerate(metrics_to_plot):
        vals = [results[n][m] for n in names]
        ax.bar(x + i * width, vals, width, label=m)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(names, rotation=20)
    ax.set_ylim(0, 1)
    ax.set_title("Model Comparison Across Metrics")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    out_path = out_path or (IMG_DIR / "model_comparison.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    return out_path


def results_to_dataframe(results: dict) -> "pd.DataFrame":
    import pandas as pd
    rows = []
    for name, m in results.items():
        rows.append({
            "model": name,
            "accuracy": round(m.get("accuracy", np.nan), 4),
            "precision": round(m.get("precision", np.nan), 4),
            "recall": round(m.get("recall", np.nan), 4),
            "f1": round(m.get("f1", np.nan), 4),
            "roc_auc": round(m.get("roc_auc", np.nan), 4),
            "cv_best_score": round(m.get("cv_best_score", np.nan), 4) if m.get("cv_best_score") is not None else None,
            "train_time_sec": m.get("train_time_sec"),
            "best_params": m.get("best_params"),
        })
    df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return df


def save_results_csv(results: dict, path: Path):
    df = results_to_dataframe(results)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def compute_feature_importance(model, feature_names: list) -> "pd.DataFrame":
    import pandas as pd
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    else:
        return pd.DataFrame({"feature": feature_names, "importance": [None] * len(feature_names)})

    if len(importances) != len(feature_names):
        n = min(len(importances), len(feature_names))
        importances, names = importances[:n], feature_names[:n]
    else:
        names = feature_names

    df = pd.DataFrame({"feature": names, "importance": importances})
    df["importance_normalized"] = df["importance"] / df["importance"].sum() if df["importance"].sum() else 0.0
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def save_feature_importance(model, feature_names: list, path: Path):
    df = compute_feature_importance(model, feature_names)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df