"""Loopback inspection API backed by the frozen WheatSeedBelt champion."""
from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.staticfiles import StaticFiles

from .dashboard_inference import (ART, MAX_FILE_BYTES, NESTED, ROOT, analyze, decode,
                                  explain_current, image_for_demo, load_model, model_path, read_json)

app = FastAPI(title="GrainVision", docs_url=None, redoc_url=None, openapi_url=None)
NO_STORE = {"Cache-Control": "no-store"}
SHAP_LOCK = Lock()


@lru_cache(maxsize=1)
def cached_model(path, modified, size):
    return load_model(path)


def model():
    path = model_path()
    info = path.stat() if path.is_file() else None
    return cached_model(path, info.st_mtime_ns if info else 0, info.st_size if info else 0)


def examples():
    return read_json(NESTED / "demonstrations.json")


def example_at(index):
    rows = examples()
    if not 0 <= index < len(rows):
        raise HTTPException(404, "Example not found.")
    return rows[index]


def decode_input(payload):
    if not (payload.startswith(b"\x89PNG\r\n\x1a\n") or payload.startswith(b"\xff\xd8\xff")):
        raise ValueError("Choose a valid JPEG or PNG capture.")
    return decode(payload)


def data_image(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def inspect(payload, operation):
    image = decode_input(payload)
    try:
        classifier, columns = model()
    except (OSError, ValueError) as error:
        raise HTTPException(503, f"Verified champion unavailable. {error}") from error
    result = analyze(image, classifier, columns)
    if operation == "explain":
        with SHAP_LOCK:
            baseline, contributions = explain_current(classifier, result["values"], result["label"])
        return {"label": result["label"], "baseline": baseline, "contributions": contributions.to_dict(),
                "probability": result["scores"][result["label"]]}
    return {"label": result["label"], "scores": result["scores"], "duration_ms": result["latency_ms"],
            "features": result["values"].iloc[0].to_dict(),
            "stages": {name: data_image(result[name]) for name in ("view", "mask", "foreground")}}


@app.get("/api/status")
def status(response: Response):
    response.headers.update(NO_STORE)
    try:
        model()
    except (OSError, ValueError):
        return {"ready": False}
    version = read_json(ART / "final_results.json")["champion"]["registry_version"]
    return {"ready": True, "model": "Logistic regression", "version": version, "experiment": "A"}


@app.get("/api/examples")
def list_examples(response: Response):
    response.headers.update(NO_STORE)
    try:
        return [{"id": i, "label": row["label"], "available": (ROOT/"images"/row["image"]).is_file()}
                for i, row in enumerate(examples())]
    except (OSError, ValueError):
        return []


@app.get("/api/examples/{index}/image")
def example_image(index: int):
    try:
        return Response(image_for_demo(example_at(index)), media_type="image/png", headers=NO_STORE)
    except (ValueError, OSError) as error:
        raise HTTPException(404, str(error)) from error


@app.post("/api/examples/{index}/{operation}")
def inspect_example(index: int, operation: Literal["analyze", "explain"], response: Response):
    response.headers.update(NO_STORE)
    try:
        return inspect(image_for_demo(example_at(index)), operation)
    except (ValueError, OSError) as error:
        raise HTTPException(422, str(error)) from error


@app.post("/api/inspection/{operation}")
async def inspect_upload(operation: Literal["analyze", "explain"], request: Request, response: Response):
    response.headers.update(NO_STORE)
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > MAX_FILE_BYTES:
            raise HTTPException(413, "Choose an image smaller than 12 MiB.")
        payload.extend(chunk)
    try:
        return await run_in_threadpool(inspect, bytes(payload), operation)
    except (ValueError, OSError) as error:
        raise HTTPException(422, str(error)) from error


@app.get("/ngu-logo.png")
def ngu_logo():
    return FileResponse("reference/phase2/ngu_logo.png", media_type="image/png")


frontend = Path("frontend/dist")
if frontend.is_dir():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
else:
    @app.get("/")
    def missing_build():
        raise HTTPException(503, "Build the frontend with npm --prefix frontend run build.")
