import io

import numpy as np
from PIL import Image
import pytest

from src.v2.dashboard_inference import (NESTED, analyze, decode, explain_current, image_for_demo, load_model,
                                        model_path, read_json)


def test_invalid_uploads():
    with pytest.raises(ValueError, match="decoded"):
        decode(b"invalid")
    b = io.BytesIO()
    Image.new("RGB",(100,100)).save(b,format="PNG")
    with pytest.raises(ValueError, match="landscape"):
        decode(b.getvalue())


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="Champion files"):
        load_model(tmp_path/"missing.joblib")


def test_real_score_and_shap():
    if not model_path().is_file():
        pytest.skip("Native model runtime is not installed")
    model, columns = load_model(model_path())
    demo = read_json(NESTED/"demonstrations.json")[0]
    try:
        data = image_for_demo(demo)
    except FileNotFoundError:
        pytest.skip("Private image cache is absent")
    result = analyze(decode(data), model, columns)
    assert list(result["values"].columns) == columns
    reference = read_json(NESTED/"demonstration_results.json")[0]
    assert result["label"] == reference["prediction"]
    assert np.allclose(list(result["scores"].values()), model.predict_proba(result["values"])[0])
    assert np.allclose(list(result["scores"].values()), list(reference["probabilities"].values()))
    base, contributions = explain_current(model, result["values"], result["label"])
    assert np.isclose(base + contributions.sum(), result["scores"][result["label"]], atol=1e-6)
    with pytest.raises(ValueError, match="kernel"):
        analyze(Image.new("RGB",(550,375),"white"), model, columns)
