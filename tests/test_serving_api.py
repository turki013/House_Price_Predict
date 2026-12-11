"""FastAPI serving tests.

A small real pipeline is trained on a slice of the training split and
injected as the artifact, so the suite passes from a clean checkout with no
committed model file. The full champion is exercised by train.py + the
parity/regression tests.
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
from data import split_frame
from modeling import candidates, model_input_cols


@pytest.fixture(scope="module")
def client():
    split = split_frame()
    cols = model_input_cols("v2")
    sample = split.train.head(800)
    pipeline = candidates("v2")["gbr_pr1_params"].fit(
        sample[cols], np.log(sample["price"].to_numpy(float)))
    api._MODEL_ARTIFACT = {
        "pipeline": pipeline,
        "feature_cols": cols,
        "champion_name": "gbr_pr1_params (test fixture)",
        "n_train": len(sample),
        "conformal": {"level": 0.90, "q_log": 0.25},
    }
    yield TestClient(api.app)
    api._MODEL_ARTIFACT = None


def test_api_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "champion_architecture" in data
    assert data["prediction_interval_level"] == 0.90


def test_api_single_prediction_valid(client):
    payload = {
        "size": 350.0,
        "district": "حي النرجس - الرياض",
        "bedrooms": 5,
        "bathrooms": 5,
        "title": "فيلا مودرن للبيع في النرجس",
        "details": "فيلا مودرن درج صالة مصعد مسبح غرفة خادمة غرفة سائق شارع 20 شمالي",
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["predicted_price_2026_sar"] > data["predicted_price_2016_sar"] > 0
    assert data["size_bucket"] == "275-400 m²"
    assert data["growth_ratio_applied"] > 1.0
    assert not data["is_district_benchmark_imputed"]
    iv = data["prediction_interval"]
    assert iv["level"] == 0.90
    assert iv["lower_2026_sar"] < data["predicted_price_2026_sar"] < iv["upper_2026_sar"]


def test_api_prediction_without_text_is_json_safe(client):
    # No details/title: street_width is NaN internally and must come back as
    # null, not invalid JSON; missing rooms must be flagged as a warning.
    res = client.post("/predict", json={"size": 300, "district": "حي غير موجود - الرياض"})
    assert res.status_code == 200
    data = res.json()
    assert data["features_used"]["street_width"] is None
    assert data["is_district_benchmark_imputed"]
    assert data["warnings"]


def test_api_rejection_on_invalid_bounds(client):
    assert client.post("/predict", json={"size": 50, "district": "النرجس"}).status_code == 422
    assert client.post("/predict", json={"size": 1500, "district": "النرجس"}).status_code == 422


def test_api_batch_prediction(client):
    req = {"properties": [{"size": 250, "district": "الياسمين"},
                          {"size": 450, "district": "العارض"}]}
    res = client.post("/predict_batch", json=req)
    assert res.status_code == 200
    assert len(res.json()) == 2


def test_api_returns_503_when_model_not_trained(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "_MODEL_ARTIFACT", None)
    monkeypatch.setattr(api, "MODEL_FILE", tmp_path / "missing.joblib")
    res = TestClient(api.app, raise_server_exceptions=False).get("/health")
    assert res.status_code == 503
    assert "train.py" in res.json()["detail"]
