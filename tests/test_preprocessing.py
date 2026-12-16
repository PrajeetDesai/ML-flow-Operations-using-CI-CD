import numpy as np
import pandas as pd
import pytest

from mlops_core.data import DataValidationError
from mlops_core.preprocessing import (
    build_preprocessing_pipeline,
    build_preprocessor,
    describe_pipeline,
    fitted_numeric_parameters,
    infer_feature_types,
    split_features_target,
)


def test_split_features_target(sample_frame):
    features, target = split_features_target(sample_frame, "target")
    assert "target" not in features.columns
    assert len(features) == len(target) == len(sample_frame)


def test_split_requires_target_column(sample_frame):
    with pytest.raises(DataValidationError):
        split_features_target(sample_frame, "label")


def test_preprocessor_imputes_scales_and_encodes(sample_frame):
    features, _ = split_features_target(sample_frame, "target")
    preprocessor = build_preprocessor(["age", "income"], ["segment"])
    transformed = preprocessor.fit_transform(features)

    # 2 scaled numeric columns + 3 one-hot columns for segments a/b/c
    assert transformed.shape == (len(features), 5)
    assert not np.isnan(transformed).any()


def test_preprocessor_requires_features():
    with pytest.raises(ValueError):
        build_preprocessor()


def test_infer_feature_types(sample_frame):
    features, _ = split_features_target(sample_frame, "target")
    assert infer_feature_types(features) == (["age", "income"], ["segment"])


def test_pipeline_returns_dataframe_with_original_names_and_index(sample_frame):
    features = sample_frame[["age", "income", "segment"]].set_index(sample_frame.index + 1000)
    output = build_preprocessing_pipeline(["age", "income"], ["segment"]).fit_transform(features)

    assert isinstance(output, pd.DataFrame)
    assert list(output.columns) == ["age", "income", "segment_a", "segment_b", "segment_c"]
    assert output.index.equals(features.index)


def test_pipeline_standardizes_numeric_features(wine_frame):
    features, _ = split_features_target(wine_frame, "target")
    output = build_preprocessing_pipeline(list(features.columns)).fit_transform(features)

    np.testing.assert_allclose(output.mean(), 0, atol=1e-9)
    np.testing.assert_allclose(output.std(ddof=0), 1, atol=1e-9)


def test_fitted_parameters_and_description(wine_frame):
    features, _ = split_features_target(wine_frame, "target")
    pipeline = build_preprocessing_pipeline(list(features.columns))
    pipeline.fit(features)

    parameters = fitted_numeric_parameters(pipeline)
    assert set(parameters) == set(features.columns)
    assert parameters["alcohol"]["mean"] == pytest.approx(features["alcohol"].mean())
    assert parameters["alcohol"]["scale"] == pytest.approx(features["alcohol"].std(ddof=0))
    assert parameters["alcohol"]["impute_value"] == pytest.approx(features["alcohol"].median())

    description = describe_pipeline(pipeline)
    assert description["numeric"]["steps"] == ["SimpleImputer(strategy='median')", "StandardScaler()"]
