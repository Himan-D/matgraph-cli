"""Unit tests for MatGraphSDK and GraphQL/REST app."""

from unittest.mock import patch

import numpy as np
import pytest

from matgraph.exceptions import ValidationError
from matgraph.sdk import MatGraphSDK


def test_sdk_predict_many_demo():
    sdk = MatGraphSDK(demo=True)
    res = sdk.predict_many(["LiFePO4", "Si"])
    assert len(res) >= 2
    assert any(r.get("formula") == "LiFePO4" for r in res)


def test_sdk_evaluate_none_when_no_ground_truth(monkeypatch):
    sdk = MatGraphSDK(demo=True)
    monkeypatch.setattr(sdk, "predict", lambda *a, **kw: [{"formula": "Si", "true_form_energy": None, "predicted_form_energy": -0.5}])
    ev = sdk.evaluate("Si")
    assert ev["formation_energy_mae"] is None


def test_sdk_to_frame_invalid_kind():
    sdk = MatGraphSDK(demo=True)
    with pytest.raises(ValidationError):
        sdk._to_frame([], "invalid")


def test_graphql_and_rest_app(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("strawberry")
    from fastapi.testclient import TestClient

    from matgraph.auth import generate_api_key
    from matgraph.graphql_app import app

    monkeypatch.setattr("matgraph.auth._keys_file", lambda: tmp_path / "keys.json")
    monkeypatch.setenv("MP_API_KEY", "dummy-mp-key")
    api_key = generate_api_key("test")

    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.post("/v1/predict", json={"formula": "Si"}).status_code == 401

    fake_row = {
        "material_id": "mp-149",
        "formula": "Si",
        "crystal_system": "Cubic",
        "true_band_gap": 1.1,
        "predicted_band_gap": None,
        "true_form_energy": 0.0,
        "predicted_form_energy": -0.01,
        "m3gnet_energy": -10.5,
        "m3gnet_forces": np.zeros((2, 3)),
        "features": {"num_elements": 1, "mean_atomic_mass": 28.0, "volume": 40.0, "density": 2.33},
        "model_used": "M3GNET",
    }

    with patch("matgraph.core.run_pipeline", return_value=[{**fake_row, "m3gnet_forces": [[0.0, 0.0, 0.0]]}]):
        r = client.post("/v1/predict", json={"formula": "Si"}, headers={"x-api-key": api_key})
        assert r.status_code == 200
        assert r.json()["count"] == 1

    with patch("matgraph.graphql_app.run_pipeline", return_value=[fake_row]):
        g = client.post(
            "/graphql",
            json={"query": '{ predictMaterial(formula: "Si") { materialId formula metrics { uncertainty } } }'},
            headers={"x-api-key": api_key},
        )
        assert g.status_code == 200
        data = g.json()["data"]["predictMaterial"]
        assert data[0]["metrics"]["uncertainty"] == 0.0
