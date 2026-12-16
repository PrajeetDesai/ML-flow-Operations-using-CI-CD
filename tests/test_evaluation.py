import warnings

import pytest
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier

from mlops_core.models import METRIC_NAMES, cross_validate_classifier, evaluate_classifier
from mlops_core.preprocessing import split_features_target


@pytest.fixture
def wine_xy(wine_frame):
    return split_features_target(wine_frame, "target")


def test_perfect_predictions(wine_xy):
    features, labels = wine_xy
    model = DecisionTreeClassifier(random_state=0).fit(features, labels)
    result = evaluate_classifier(model, features, labels)

    assert result.metrics == {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert result.labels == ["0", "1", "2"]
    assert result.confusion_matrix == [[59, 0, 0], [0, 71, 0], [0, 0, 48]]
    assert set(result.classification_report) >= {"0", "1", "2", "macro avg", "weighted avg"}
    assert "macro avg" in result.classification_report_text


def test_classes_never_predicted_score_zero_without_warnings(wine_xy):
    features, labels = wine_xy
    model = DummyClassifier(strategy="most_frequent").fit(features, labels)  # always predicts class 1

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = evaluate_classifier(model, features, labels)

    assert result.metrics["accuracy"] == pytest.approx(71 / 178, abs=1e-6)
    assert result.classification_report["0"]["precision"] == 0.0
    assert [row[1] for row in result.confusion_matrix] == [59, 71, 48]  # everything in column "1"
    assert sum(map(sum, result.confusion_matrix)) == 178


def test_cross_validation_scores_are_complete_and_deterministic(wine_xy):
    features, labels = wine_xy
    model = DecisionTreeClassifier(random_state=0)
    first = cross_validate_classifier(model, features, labels, folds=5, random_state=42)
    second = cross_validate_classifier(model, features, labels, folds=5, random_state=42)

    assert set(first) == set(METRIC_NAMES)
    assert all(len(first[metric]["folds"]) == 5 for metric in METRIC_NAMES)
    assert first == second
