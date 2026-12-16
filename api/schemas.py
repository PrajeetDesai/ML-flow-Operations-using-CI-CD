"""Request and response models (Pydantic). They define the API contract shown in /docs.

The feature fields follow the data contract in configs/schemas/wine.yaml: same names, units and
physical bounds (tests/test_api.py checks they stay in step). Values are raw measurements: the
model's own preprocessor scales them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_BATCH_SIZE = 1000

# One real sample of each class from the Wine dataset, used as documentation examples.
EXAMPLE_CLASS_0 = {
    "alcohol": 14.23, "malic_acid": 1.71, "ash": 2.43, "alcalinity_of_ash": 15.6, "magnesium": 127.0,
    "total_phenols": 2.8, "flavanoids": 3.06, "nonflavanoid_phenols": 0.28, "proanthocyanins": 2.29,
    "color_intensity": 5.64, "hue": 1.04, "od280_od315_of_diluted_wines": 3.92, "proline": 1065.0,
}
EXAMPLE_CLASS_1 = {
    "alcohol": 12.37, "malic_acid": 0.94, "ash": 1.36, "alcalinity_of_ash": 10.6, "magnesium": 88.0,
    "total_phenols": 1.98, "flavanoids": 0.57, "nonflavanoid_phenols": 0.28, "proanthocyanins": 0.42,
    "color_intensity": 1.95, "hue": 1.05, "od280_od315_of_diluted_wines": 1.82, "proline": 520.0,
}
EXAMPLE_CLASS_2 = {
    "alcohol": 12.86, "malic_acid": 1.35, "ash": 2.32, "alcalinity_of_ash": 18.0, "magnesium": 122.0,
    "total_phenols": 1.51, "flavanoids": 1.25, "nonflavanoid_phenols": 0.21, "proanthocyanins": 0.94,
    "color_intensity": 4.1, "hue": 0.76, "od280_od315_of_diluted_wines": 1.29, "proline": 630.0,
}


class WineFeatures(BaseModel):
    """The 13 chemical measurements of one wine sample, in raw units.

    Strict: every field must be a JSON number (text such as "12.5", booleans and null are rejected),
    finite, within its physical bounds, and no other fields are allowed.
    """

    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, json_schema_extra={"examples": [EXAMPLE_CLASS_0]}
    )

    alcohol: float = Field(ge=0, le=100, description="Alcohol content (% vol)")
    malic_acid: float = Field(ge=0, description="Malic acid (g/L)")
    ash: float = Field(ge=0, description="Ash (g/L)")
    alcalinity_of_ash: float = Field(ge=0, description="Alcalinity of ash")
    magnesium: float = Field(ge=0, description="Magnesium (mg/L)")
    total_phenols: float = Field(ge=0, description="Total phenols")
    flavanoids: float = Field(ge=0, description="Flavanoids")
    nonflavanoid_phenols: float = Field(ge=0, description="Nonflavanoid phenols")
    proanthocyanins: float = Field(ge=0, description="Proanthocyanins")
    color_intensity: float = Field(ge=0, description="Color intensity")
    hue: float = Field(ge=0, description="Hue")
    od280_od315_of_diluted_wines: float = Field(ge=0, description="OD280/OD315 of diluted wines")
    proline: float = Field(ge=0, description="Proline (mg/L)")


FEATURE_NAMES = tuple(WineFeatures.model_fields)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"instances": [EXAMPLE_CLASS_0]}]})

    instances: list[WineFeatures] = Field(
        min_length=1, max_length=MAX_BATCH_SIZE,
        description=f"Samples to classify (1 to {MAX_BATCH_SIZE}); predictions come back in the same order.",
    )


class ModelReference(BaseModel):
    name: str = Field(description="Registered model name in MLflow")
    version: str = Field(description="Registered model version that produced the predictions")
    alias: str | None = Field(description="Registry alias the version was loaded through")


class Prediction(BaseModel):
    predicted_class: int = Field(description="Predicted cultivar class (0, 1 or 2)")
    probabilities: dict[str, float] = Field(description="Probability of each class, keyed by class label")


class PredictionResponse(BaseModel):
    request_id: str = Field(description="Identifies this request's records in the prediction log (monitoring)")
    model: ModelReference
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"] = Field(description="'ok' when a model is loaded and predictions work")
    project: str
    version: str = Field(description="API (package) version")
    model_loaded: bool
    model_version: str | None = Field(default=None, description="Registered version being served")
    detail: str | None = Field(default=None, description="Why no model is loaded")


class ModelInfoResponse(BaseModel):
    name: str
    version: str
    alias: str | None
    uri: str = Field(description="MLflow model URI of the exact version served")
    model_type: str | None = Field(description="Algorithm selected by training")
    description: str = Field(description="Why training selected this model")
    created_at: datetime = Field(description="When the version was registered")
    loaded_at: datetime = Field(description="When this API loaded it")
    training_run_id: str | None
    features: list[str] = Field(description="Input columns the model expects, in order")
    classes: list[int] = Field(description="Classes the model can predict")
    metrics: dict[str, float] = Field(description="Selected model's test-set and cross-validation scores")
    lineage: dict[str, str] = Field(description="SHA-256 of the data, preprocessor and model it was built from")
    promotion: dict[str, str] = Field(description="Latest promotion decision recorded in the registry")


class ErrorResponse(BaseModel):
    detail: str
