"""FastAPI service: /health, /model-info, /predict, input validation, error responses and API docs.

The served model is a real champion loaded from a private copy of the throwaway SQLite registry in
conftest.py, the way production loads it (never the real tracking server). Failure cases use a model
service with a stub loader.
"""

import json
from datetime import datetime, timezone

import numpy as np
import pytest
from conftest import MODEL_NAME, copy_tracking_store
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from api.main import create_app
from api.model_service import ModelService, ModelUnavailableError, ServedModel, check_compatible
from api.routes.predict import REQUEST_EXAMPLES
from api.schemas import (
    EXAMPLE_CLASS_0,
    EXAMPLE_CLASS_1,
    EXAMPLE_CLASS_2,
    FEATURE_NAMES,
    MAX_BATCH_SIZE,
    PredictionRequest,
    WineFeatures,
)
from mlops_core import __version__
from mlops_core.data import load_dataset
from mlops_core.models import load_model
from mlops_core.monitoring.prediction_log import read_prediction_log
from mlops_core.pipelines.training import training_paths
from mlops_core.tracking.errors import TrackingError
from mlops_core.tracking.model_registry import CHAMPION, LINEAGE_TAGS, VERSION_METRICS, ModelRegistry, VersionInfo

ENDPOINTS = {"/health": "get", "/model-info": "get", "/predict": "post"}


@pytest.fixture(scope="module")
def champion_config(mlflow_store, tmp_path_factory):
    """Config pointing at a private registry copy in which version 2 has been promoted to champion."""
    config, *_ = mlflow_store
    config = copy_tracking_store(config, tmp_path_factory.mktemp("api-registry"))
    ModelRegistry(config.mlflow, MlflowClient(config.mlflow.tracking_uri)).promote()
    # The registry's run outputs are shared with other modules; the prediction log is this module's own
    paths = config.paths.model_copy(update={"prediction_log_dir": tmp_path_factory.mktemp("api-predictions")})
    return config.model_copy(update={"paths": paths})


@pytest.fixture(scope="module")
def client(champion_config):
    """The API with its default model service: loads the champion at startup."""
    with TestClient(create_app(champion_config)) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def local_model(champion_config):
    """The model training saved locally for version 2: the reference the API must agree with."""
    return load_model(training_paths(champion_config).model)


@pytest.fixture(scope="module")
def wine_rows(champion_config):
    """All 178 samples of the raw dataset, without the target."""
    return load_dataset(champion_config.raw_data_path).drop(columns=[champion_config.data.target_column])


def request_body(*samples) -> dict:
    return {"instances": list(samples)}


def without(sample: dict, field: str) -> dict:
    return {key: value for key, value in sample.items() if key != field}


def stub_service(config, loader, retry_interval=3600.0):
    return create_app(config, ModelService(loader, retry_interval=retry_interval))


def failing_loader(message="MLflow tracking server is not reachable"):
    def load():
        raise TrackingError(message)

    return load


class StubModel:
    """Takes the API's features; ``predict`` fails, to exercise the 500 handler."""

    feature_names_in_ = np.array(FEATURE_NAMES, dtype=object)
    classes_ = np.array([0, 1, 2])

    def predict(self, frame):
        raise RuntimeError("secret internal detail")

    def predict_proba(self, frame):
        raise RuntimeError("secret internal detail")


def stub_served(model=None) -> ServedModel:
    info = VersionInfo(
        name=MODEL_NAME, version="9", created=datetime.now(timezone.utc), run_id=None, aliases=(CHAMPION,),
        description="", tags={}, model_type=None, metrics={}, lineage={},
    )
    return ServedModel(
        model=model or StubModel(), name=MODEL_NAME, version="9", alias=CHAMPION, uri=f"models:/{MODEL_NAME}/9",
        info=info, loaded_at=datetime.now(timezone.utc),
    )


# ---------------------------------------------------------------- GET /health


def test_health_reports_the_served_model(client, project_config):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok", "project": project_config.project.name, "version": __version__,
        "model_loaded": True, "model_version": "2", "detail": None,
    }


def test_health_is_503_with_the_reason_when_no_model_is_loaded(tmp_config):
    with TestClient(stub_service(tmp_config, failing_loader())) as test_client:
        response = test_client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert (body["status"], body["model_loaded"], body["model_version"]) == ("unavailable", False, None)
    assert "tracking server is not reachable" in body["detail"]


def test_no_champion_yet_is_reported(mlflow_store, tmp_path):
    config = copy_tracking_store(mlflow_store[0], tmp_path)  # versions 1 and 2, neither promoted
    with TestClient(create_app(config)) as test_client:
        response = test_client.get("/health")

    assert response.status_code == 503
    assert "no 'champion' version yet" in response.json()["detail"]


def test_api_recovers_once_the_model_can_be_loaded(tmp_config):
    attempts = []

    def flaky_loader():
        attempts.append(1)
        if len(attempts) == 1:
            raise TrackingError("tracking server starting")
        return stub_served()

    with TestClient(stub_service(tmp_config, flaky_loader, retry_interval=0)) as test_client:
        assert len(attempts) == 1  # startup attempt failed
        response = test_client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_version"] == "9"
    assert len(attempts) == 2


def test_failed_load_is_not_retried_before_the_interval():
    attempts = []

    def loader():
        attempts.append(1)
        raise TrackingError("down")

    service = ModelService(loader, retry_interval=3600)
    assert service.load() is False
    for _ in range(3):
        with pytest.raises(ModelUnavailableError, match="down"):
            service.get()
    assert len(attempts) == 1


# ---------------------------------------------------------------- GET /model-info


def test_model_info_describes_the_champion(client, champion_config):
    response = client.get("/model-info")

    assert response.status_code == 200
    info = response.json()
    registry = ModelRegistry(champion_config.mlflow, MlflowClient(champion_config.mlflow.tracking_uri))
    expected = registry.get("2")
    assert (info["name"], info["version"], info["alias"]) == (MODEL_NAME, "2", CHAMPION)
    assert info["uri"] == f"models:/{MODEL_NAME}/2"
    assert info["model_type"] == expected.model_type
    assert info["description"] == expected.description != ""
    assert info["training_run_id"] == expected.run_id
    assert sorted(info["features"]) == sorted(FEATURE_NAMES)
    assert info["classes"] == [0, 1, 2]
    assert set(info["metrics"]) == set(VERSION_METRICS)
    assert info["metrics"]["test_f1"] == pytest.approx(expected.metrics["test_f1"])
    assert set(info["lineage"]) == set(LINEAGE_TAGS)
    assert info["promotion"]["promotion_decision"] == "promoted"
    assert info["promotion"]["promoted_over"] == "none"
    assert datetime.fromisoformat(info["created_at"]) <= datetime.fromisoformat(info["loaded_at"])


# ---------------------------------------------------------------- POST /predict


def test_predict_one_sample(client):
    response = client.post("/predict", json=request_body(EXAMPLE_CLASS_0))

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == {"name": MODEL_NAME, "version": "2", "alias": CHAMPION}
    [prediction] = body["predictions"]
    assert prediction["predicted_class"] == 0
    assert set(prediction["probabilities"]) == {"0", "1", "2"}
    assert sum(prediction["probabilities"].values()) == pytest.approx(1, abs=1e-5)


def test_predict_batch_keeps_the_order_and_matches_the_trained_model(client, local_model, wine_rows):
    response = client.post("/predict", json=request_body(*wine_rows.to_dict(orient="records")))

    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == len(wine_rows) == 178
    np.testing.assert_array_equal([p["predicted_class"] for p in predictions], local_model.predict(wine_rows))
    expected = local_model.predict_proba(wine_rows)
    returned = np.array([[p["probabilities"][str(label)] for label in (0, 1, 2)] for p in predictions])
    np.testing.assert_allclose(returned, expected, atol=1e-6)
    for p in predictions:  # the predicted class is the most probable one
        assert p["predicted_class"] == int(max(p["probabilities"], key=p["probabilities"].get))


def test_documentation_examples_are_classified_correctly(client):
    response = client.post("/predict", json=request_body(EXAMPLE_CLASS_0, EXAMPLE_CLASS_1, EXAMPLE_CLASS_2))

    assert [p["predicted_class"] for p in response.json()["predictions"]] == [0, 1, 2]


def test_feature_order_in_the_request_does_not_matter(client):
    reordered = dict(reversed(list(EXAMPLE_CLASS_1.items())))
    first = client.post("/predict", json=request_body(EXAMPLE_CLASS_1)).json()["predictions"]
    second = client.post("/predict", json=request_body(reordered)).json()["predictions"]
    assert first == second


def test_largest_allowed_batch_is_accepted(client):
    response = client.post("/predict", json=request_body(*[EXAMPLE_CLASS_2] * MAX_BATCH_SIZE))

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == MAX_BATCH_SIZE


# ---------------------------------------------------------------- invalid input: 422


INVALID_BODIES = {
    "missing field": (request_body(without(EXAMPLE_CLASS_0, "proline")), ("instances", 0, "proline"), "missing"),
    "unknown field": (request_body({**EXAMPLE_CLASS_0, "colour": 3.0}), ("instances", 0, "colour"), "extra_forbidden"),
    "text value": (request_body({**EXAMPLE_CLASS_0, "alcohol": "high"}), ("instances", 0, "alcohol"), "float_type"),
    "numeric text": (request_body({**EXAMPLE_CLASS_0, "alcohol": "13.2"}), ("instances", 0, "alcohol"), "float_type"),
    "boolean value": (request_body({**EXAMPLE_CLASS_0, "hue": True}), ("instances", 0, "hue"), "float_type"),
    "null value": (request_body({**EXAMPLE_CLASS_0, "hue": None}), ("instances", 0, "hue"), "float_type"),
    "negative value": (request_body({**EXAMPLE_CLASS_0, "ash": -0.1}), ("instances", 0, "ash"), "greater_than_equal"),
    "alcohol over 100%": (request_body({**EXAMPLE_CLASS_0, "alcohol": 120}), ("instances", 0, "alcohol"), "less_than_equal"),
    "error in a later sample": (
        request_body(EXAMPLE_CLASS_0, {**EXAMPLE_CLASS_1, "flavanoids": -2}), ("instances", 1, "flavanoids"),
        "greater_than_equal",
    ),
    "empty batch": (request_body(), ("instances",), "too_short"),
    "batch too large": (request_body(*[EXAMPLE_CLASS_0] * (MAX_BATCH_SIZE + 1)), ("instances",), "too_long"),
    "no instances": ({}, ("instances",), "missing"),
    "bare sample without instances": (EXAMPLE_CLASS_0, ("instances",), "missing"),
    "instances not a list": ({"instances": EXAMPLE_CLASS_0}, ("instances",), "list_type"),
    "unknown top-level field": ({**request_body(EXAMPLE_CLASS_0), "model": "x"}, ("model",), "extra_forbidden"),
}


@pytest.mark.parametrize("body, location, error_type", INVALID_BODIES.values(), ids=INVALID_BODIES.keys())
def test_invalid_input_is_rejected_with_its_location(client, body, location, error_type):
    response = client.post("/predict", json=body)

    assert response.status_code == 422
    errors = response.json()["detail"]
    assert {"loc": ["body", *location], "type": error_type} in [{"loc": e["loc"], "type": e["type"]} for e in errors]


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_rejected(client, value):
    raw = json.dumps(request_body(EXAMPLE_CLASS_0)).replace('"alcohol": 14.23', f'"alcohol": {value}')
    response = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert (error["loc"], error["type"], error["input"]) == (["body", "instances", 0, "alcohol"], "finite_number", value)


def test_validation_errors_echo_only_the_offending_value(client):
    negative = client.post("/predict", json=request_body({**EXAMPLE_CLASS_0, "ash": -0.1})).json()["detail"]
    assert [(e["loc"][-1], e["input"], e["msg"]) for e in negative] == [
        ("ash", -0.1, "Input should be greater than or equal to 0")
    ]
    too_many = client.post("/predict", json=request_body(*[EXAMPLE_CLASS_0] * (MAX_BATCH_SIZE + 1)))
    assert "input" not in too_many.json()["detail"][0]  # the batch is not sent back
    assert len(too_many.content) < 500


@pytest.mark.parametrize(
    "content, content_type",
    [('{"instances": [', "application/json"), ("alcohol=14.2", "application/x-www-form-urlencoded"), ("", "application/json")],
    ids=["malformed JSON", "form data", "empty body"],
)
def test_bodies_that_are_not_json_objects_are_rejected(client, content, content_type):
    response = client.post("/predict", content=content, headers={"Content-Type": content_type})

    assert response.status_code == 422
    assert response.json()["detail"]


def test_wrong_method_and_unknown_path(client):
    assert client.get("/predict").status_code == 405
    assert client.get("/predictions").status_code == 404


# ---------------------------------------------------------------- unavailable model and unexpected errors


@pytest.mark.parametrize("method, path", [("get", "/model-info"), ("post", "/predict")])
def test_model_endpoints_are_503_when_no_model_is_loaded(tmp_config, method, path):
    with TestClient(stub_service(tmp_config, failing_loader("no champion"))) as test_client:
        response = test_client.request(method, path, json=request_body(EXAMPLE_CLASS_0))

    assert response.status_code == 503
    assert response.json() == {"detail": "No model is loaded: no champion"}


# ---------------------------------------------------------------- prediction log (monitoring input)


def test_predictions_are_logged_for_monitoring(client, champion_config):
    samples = [EXAMPLE_CLASS_0, EXAMPLE_CLASS_1, EXAMPLE_CLASS_2]
    response = client.post("/predict", json=request_body(*samples))

    assert response.status_code == 200
    body = response.json()
    log = read_prediction_log(champion_config.paths.prediction_log_dir)
    logged = log.frame[log.frame["request_id"] == body["request_id"]].reset_index(drop=True)
    assert len(logged) == 3 and log.unreadable_records == 0
    for (_, row), sample, prediction in zip(logged.iterrows(), samples, body["predictions"], strict=True):
        assert {name: row[name] for name in FEATURE_NAMES} == sample
        assert row["prediction"] == prediction["predicted_class"]
        assert row["confidence"] == max(prediction["probabilities"].values())
        assert (row["model_name"], row["model_version"], row["model_alias"]) == (MODEL_NAME, "2", CHAMPION)


def test_each_request_gets_its_own_id(client):
    ids = {client.post("/predict", json=request_body(EXAMPLE_CLASS_0)).json()["request_id"] for _ in range(3)}
    assert len(ids) == 3


def test_rejected_requests_are_not_logged(client, champion_config):
    before = len(read_prediction_log(champion_config.paths.prediction_log_dir).frame)
    response = client.post("/predict", json=request_body({**EXAMPLE_CLASS_0, "alcohol": -1}))

    assert response.status_code == 422
    assert len(read_prediction_log(champion_config.paths.prediction_log_dir).frame) == before


def test_prediction_logging_can_be_switched_off(tmp_config, local_model):
    monitoring = tmp_config.monitoring.model_copy(update={"log_predictions": False})
    config = tmp_config.model_copy(update={"monitoring": monitoring})
    with TestClient(stub_service(config, lambda: stub_served(local_model))) as test_client:
        response = test_client.post("/predict", json=request_body(EXAMPLE_CLASS_0))

    assert response.status_code == 200
    assert not config.paths.prediction_log_dir.exists()


def test_a_failing_prediction_log_does_not_fail_the_prediction(tmp_config, local_model, caplog):
    blocker = tmp_config.paths.prediction_log_dir
    blocker.parent.mkdir(parents=True)
    blocker.write_text("a file where the log folder should be")
    with TestClient(stub_service(tmp_config, lambda: stub_served(local_model))) as test_client:
        response = test_client.post("/predict", json=request_body(EXAMPLE_CLASS_0))

    assert response.status_code == 200
    assert response.json()["predictions"][0]["predicted_class"] == 0
    assert "Prediction log not written" in caplog.text


def test_unexpected_errors_return_500_without_internals(tmp_config):
    app = stub_service(tmp_config, stub_served)
    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.post("/predict", json=request_body(EXAMPLE_CLASS_0))

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error; see the API log for details"}
    assert "secret internal detail" not in response.text


def test_incompatible_models_are_not_served():
    class WrongFeatures(StubModel):
        feature_names_in_ = np.array(["alcohol", "colour"], dtype=object)

    class NoProbabilities:
        feature_names_in_ = StubModel.feature_names_in_

    with pytest.raises(ModelUnavailableError, match="Model expects features"):
        check_compatible(WrongFeatures())
    with pytest.raises(ModelUnavailableError, match="class probabilities"):
        check_compatible(NoProbabilities())
    check_compatible(StubModel())


# ---------------------------------------------------------------- documentation


def test_swagger_ui_and_redoc_are_served(client):
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "swagger-ui" in docs.text and "/openapi.json" in docs.text
    assert client.get("/redoc").status_code == 200
    assert client.get("/", follow_redirects=False).headers["location"] == "/docs"


def test_openapi_documents_every_endpoint(client):
    spec = client.get("/openapi.json").json()

    assert spec["info"]["version"] == __version__
    assert {path: set(ops) for path, ops in spec["paths"].items()} == {p: {m} for p, m in ENDPOINTS.items()}
    for path, method in ENDPOINTS.items():
        operation = spec["paths"][path][method]
        assert operation["summary"] and operation["description"]
        assert "503" in operation["responses"]
    predict = spec["paths"]["/predict"]["post"]
    assert "422" in predict["responses"]
    assert set(predict["requestBody"]["content"]["application/json"]["examples"]) == {"single", "batch", "invalid"}
    features = spec["components"]["schemas"]["WineFeatures"]
    assert set(features["required"]) == set(FEATURE_NAMES)
    assert features["additionalProperties"] is False


def test_documentation_examples_behave_as_described(client):
    for name, example in REQUEST_EXAMPLES.items():
        response = client.post("/predict", json=example["value"])
        assert response.status_code == (422 if name == "invalid" else 200), name
    PredictionRequest.model_validate(REQUEST_EXAMPLES["batch"]["value"])


def test_request_schema_follows_the_data_contract(wine_schema):
    columns = {name: rule for name, rule in wine_schema.columns.items() if name != wine_schema.target}
    assert list(FEATURE_NAMES) == list(columns)
    schema = WineFeatures.model_json_schema()["properties"]
    for name, rule in columns.items():
        assert schema[name]["description"] == rule.description
        assert schema[name].get("minimum") == rule.min
        assert schema[name].get("maximum") == rule.max
