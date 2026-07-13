import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.dummy import DummyClassifier

from src.models.evaluate import evaluate_model


def test_evaluate_model_returns_expected_keys():
    X = np.random.rand(50, 3)
    y = np.array([0, 1] * 25)
    clf = DummyClassifier(strategy="stratified", random_state=0).fit(X, y)

    metrics = evaluate_model(clf, X, y)
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"]:
        assert key in metrics


def test_evaluate_model_metric_ranges():
    X = np.random.rand(50, 3)
    y = np.array([0, 1] * 25)
    clf = DummyClassifier(strategy="stratified", random_state=0).fit(X, y)

    metrics = evaluate_model(clf, X, y)
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        assert 0.0 <= metrics[key] <= 1.0


def test_confusion_matrix_shape():
    X = np.random.rand(50, 3)
    y = np.array([0, 1] * 25)
    clf = DummyClassifier(strategy="stratified", random_state=0).fit(X, y)

    metrics = evaluate_model(clf, X, y)
    cm = np.array(metrics["confusion_matrix"])
    assert cm.shape == (2, 2)
    assert cm.sum() == len(y)
