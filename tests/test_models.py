import pytest

from mlops_core.models import load_model, save_model
from mlops_core.preprocessing import build_preprocessor


def test_save_and_load_round_trip(tmp_path):
    preprocessor = build_preprocessor(["age"], ["segment"])
    path = save_model(preprocessor, tmp_path / "models" / "preprocessor.joblib")
    loaded = load_model(path)
    assert loaded.get_params().keys() == preprocessor.get_params().keys()


def test_load_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
