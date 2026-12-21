import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.v2.dashboard_inference import MAX_FILE_BYTES, NESTED, analyze, decode, image_for_demo, read_json
from src.v2.grainvision_api import app, model

client = TestClient(app)


def test_rejects_invalid_and_oversized_uploads():
    assert client.post("/api/inspection/analyze", content=b"garbage").status_code == 422
    assert client.post("/api/inspection/analyze", content=b"x" * (MAX_FILE_BYTES+1)).status_code == 413
    assert client.post("/api/examples/987/analyze").status_code == 404


def test_blank_png_fails_segmentation():
    if not client.get("/api/status").json()["ready"]:
        pytest.skip("The portable archive does not include the model")
    buffer = io.BytesIO()
    Image.new("RGB", (550,375), "white").save(buffer, format="PNG")
    response = client.post("/api/inspection/analyze", content=buffer.getvalue())
    assert response.status_code == 422
    assert "kernel" in response.json()["detail"].lower()
    assert "scores" not in response.json()


def test_example_upload_and_shap_match_direct_champion():
    rows = read_json(NESTED/"demonstrations.json")
    saved = read_json(NESTED/"demonstration_results.json")
    if not all(x["available"] for x in client.get("/api/examples").json()):
        pytest.skip("Local WheatSeedBelt source images required")
    classifier, columns = model()
    for index, row in enumerate(rows):
        payload = image_for_demo(row)
        direct = analyze(decode(payload), classifier, columns)
        response = client.post(f"/api/examples/{index}/analyze")
        assert response.status_code == 200
        result = response.json()
        assert result["label"] == direct["label"] == saved[index]["prediction"]
        assert result["features"] == direct["values"].iloc[0].to_dict()
        assert np.allclose(list(result["scores"].values()), list(direct["scores"].values()), atol=1e-12)
        assert set(result["stages"]) == {"view", "mask", "foreground"}
        assert all(image.startswith("data:image/png;base64,") for image in result["stages"].values())
    difficult = next(i for i,r in enumerate(saved) if r["reference"] != r["prediction"])
    payload = image_for_demo(rows[difficult])
    prediction = client.post("/api/inspection/analyze", content=payload).json()
    reference = saved[difficult]
    assert prediction["label"] == reference["prediction"]
    assert np.allclose(list(prediction["scores"].values()), list(reference["probabilities"].values()), atol=1e-12)
    explanation = client.post("/api/inspection/explain", content=payload).json()
    assert explanation["label"] == prediction["label"]
    assert np.isclose(explanation["baseline"] + sum(explanation["contributions"].values()),
                      prediction["scores"][prediction["label"]], atol=1e-10)
