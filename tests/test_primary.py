from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from fastapi.testclient import TestClient

from src.v2.research_api import app

ROOT=Path("artifacts/research")
LABELS=["FDK","Healthy","Unhealthy"]


def test_primary_population():
    d=pd.read_csv(ROOT/"cohort.csv")
    assert len(d)==3311
    assert d.groupby("group").partition.nunique().max()==1
    assert d.groupby("partition").size().to_dict()==dict(evaluation=632,train=1828,validation=851)
    assert all(d[c].is_unique for c in ("sample_id","raw_sha256","png_sha256"))


def test_validation_selection_and_frozen_scores():
    roles=json.loads((ROOT/"selection.json").read_text())
    result=json.loads((ROOT/"evaluation.json").read_text())
    val={}
    ids=None
    for name,metrics in result.items():
        p=ROOT/"runs"/name
        v=pd.read_csv(p/"validation.csv")
        val[name]=f1_score(v.label,v[LABELS].idxmax(axis=1),average="macro")
        t=pd.read_csv(p/"evaluation.csv")
        if ids is None:ids=t.sample_id.tolist()
        assert ids==t.sample_id.tolist() and len(ids)==632
        assert set(v.sample_id).isdisjoint(ids)
        np.testing.assert_allclose(t[LABELS].sum(axis=1),1,atol=1e-5)
        assert f1_score(t.label,t[LABELS].idxmax(axis=1),average="macro")==pytest.approx(metrics["macro_f1"])
    assert val[roles["champion"]]==max(val[n] for n in roles["order"])


def test_research_api_validation():
    c=TestClient(app)
    assert c.get("/api/status").json() == {
        "ready": True, "model": "resnet18_neutral", "champion": "resnet18_neutral",
    }
    assert c.post("/api/inspection/analyze",content=b"invalid").status_code==422
    assert c.post("/api/inspection/analyze",content=b"x"*(12*1024*1024+1)).status_code==413
    assert c.get("/api/examples/999/image").status_code==404


def test_research_example_gradcam():
    c=TestClient(app)
    if not c.get("/api/examples").json()[0]["available"]:
        pytest.skip("Requires verified local capture")
    a=c.post("/api/examples/0/analyze").json()
    e=c.post("/api/examples/0/explain").json()
    assert a["model"] == e["model"] == "resnet18_neutral"
    assert a["label"] == e["label"]
    assert e["scope"] == "prediction"
    assert a["scores"][a["label"]]==pytest.approx(e["probability"],abs=1e-6)
    assert e["overlay"].startswith("data:image/png;base64,")
    assert e["inside"] is None or 0<=e["inside"]<=1
    assert len(a["comparison"])==2
