import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from mlops_core.models import build_model


def test_logistic_regression_defaults_are_pinned():
    model = build_model("logistic_regression", random_state=42)
    assert isinstance(model, LogisticRegression)
    params = model.get_params()
    assert (params["solver"], params["max_iter"], params["random_state"]) == ("lbfgs", 1000, 42)


def test_configured_hyperparameters_override_defaults():
    model = build_model("random_forest", {"n_estimators": 10, "max_depth": 3}, random_state=7)
    assert isinstance(model, RandomForestClassifier)
    assert (model.n_estimators, model.max_depth, model.random_state) == (10, 3, 7)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unknown model 'svm'"):
        build_model("svm", random_state=42)


def test_unknown_hyperparameter_is_rejected():
    with pytest.raises(ValueError, match="Invalid hyperparameters for 'random_forest'"):
        build_model("random_forest", {"trees": 10}, random_state=42)
