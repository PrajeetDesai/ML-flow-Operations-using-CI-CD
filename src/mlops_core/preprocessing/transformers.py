"""Reusable scikit-learn preprocessing components."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlops_core.data.validation import validate_dataframe


def build_preprocessor(
    numeric_features: Sequence[str] = (),
    categorical_features: Sequence[str] = (),
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer.

    Numeric columns: median imputation + standard scaling.
    Categorical columns: most-frequent imputation + one-hot encoding (unknown categories ignored).
    Columns not listed are dropped. Output columns keep their original names.
    """
    if not numeric_features and not categorical_features:
        raise ValueError("Provide at least one numeric or categorical feature")

    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
        )
        transformers.append(("numeric", numeric_pipeline, list(numeric_features)))
    if categorical_features:
        categorical_pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, list(categorical_features)))

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_preprocessing_pipeline(
    numeric_features: Sequence[str] = (),
    categorical_features: Sequence[str] = (),
) -> Pipeline:
    """Unfitted preprocessing Pipeline that returns pandas DataFrames (column names and index kept).

    Fit it on training data only; use ``transform`` for test data and for inference.
    """
    pipeline = Pipeline([("features", build_preprocessor(numeric_features, categorical_features))])
    return pipeline.set_output(transform="pandas")


def infer_feature_types(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split feature columns into (numeric, categorical) by dtype."""
    numeric = [
        name for name in features.columns
        if is_numeric_dtype(features[name]) and not is_bool_dtype(features[name])
    ]
    categorical = [name for name in features.columns if name not in numeric]
    return numeric, categorical


def fitted_numeric_parameters(pipeline: Pipeline) -> dict[str, dict[str, float]]:
    """Per numeric feature: the imputation value and the scaler's mean and scale learned in ``fit``."""
    column_transformer: ColumnTransformer = pipeline.named_steps["features"]
    numeric_columns = next(
        (columns for name, _, columns in column_transformer.transformers_ if name == "numeric"), []
    )
    if not numeric_columns:
        return {}

    numeric_pipeline = column_transformer.named_transformers_["numeric"]
    imputer = numeric_pipeline.named_steps["impute"]
    scaler = numeric_pipeline.named_steps["scale"]
    return {
        column: {
            "impute_value": float(impute_value),
            "mean": float(mean),
            "scale": float(scale),
        }
        for column, impute_value, mean, scale in zip(
            numeric_columns, imputer.statistics_, scaler.mean_, scaler.scale_, strict=True
        )
    }


def describe_pipeline(pipeline: Pipeline) -> dict[str, Any]:
    """Readable description of the transformer steps per column group."""
    column_transformer: ColumnTransformer = pipeline.named_steps["features"]
    return {
        name: {"columns": list(columns), "steps": [repr(step) for _, step in transformer.steps]}
        for name, transformer, columns in column_transformer.transformers
    }


def split_features_target(
    frame: pd.DataFrame, target_column: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into features (X) and target (y)."""
    validate_dataframe(frame, [target_column])
    return frame.drop(columns=[target_column]), frame[target_column]
