"""Inspect a compatible kernel using the validation-selected CNN and its Grad-CAM."""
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

import json

MAX_FILE_BYTES = 12 * 1024 * 1024


def read_json(path):
    return json.loads(path.read_text())


app = FastAPI(title="GrainVision", docs_url=None, redoc_url=None, openapi_url=None)
NO_STORE = {"Cache-Control": "no-store"}
import hashlib
import time

import numpy as np
import torch
from PIL import Image

from scripts.evaluate_primary import gradcam
from scripts.prepare_primary import crop
from scripts.train_primary import LABELS, RUNS, network, tensor

torch.set_num_threads(2)
INFERENCE_LOCK = Lock()
CACHE = Path("private/examples")


def roles():
    return read_json(Path("artifacts/research/selection.json"))


def examples():
    return read_json(Path("artifacts/research/examples.json"))


def image_for_demo(row):
    payload = (CACHE / row["image"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["png_sha256"]:
        raise ValueError("Example checksum mismatch.")
    return payload


@lru_cache(maxsize=2)
def classifier(name):
    meta = read_json(RUNS / name / "completed.json")
    net, layer, _ = network(meta["architecture"])
    net.load_state_dict(torch.load(RUNS/name/"model.pt", map_location="cpu"))
    net.eval()
    return net, layer, meta


def cnn_choices():
    return list(dict.fromkeys(next(n for n in roles()["order"] if n.startswith(arch))
                              for arch in ("resnet18", "efficientnet_b0")))


def example_at(index):
    rows = examples()
    if not 0 <= index < len(rows):
        raise HTTPException(404, "Example not found.")
    return rows[index]


def decode_input(payload):
    if not (payload.startswith(b"\x89PNG\r\n\x1a\n") or payload.startswith(b"\xff\xd8\xff")):
        raise ValueError("Choose a valid JPEG or PNG capture.")
    try:
        with Image.open(BytesIO(payload)) as image:
            w, h = image.size
            if w < 320 or h < 200 or w*h > 16_000_000 or not 1.2 <= w/h <= 1.8:
                raise ValueError("Choose a landscape WheatSeedBelt-style capture.")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Choose a single-frame capture.")
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Image could not be decoded.") from error


def data_image(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def inspect(payload, operation):
    image = decode_input(payload)
    rgb, mask = crop(image.resize((550,375), Image.Resampling.LANCZOS))
    selected = roles()["champion"]
    with INFERENCE_LOCK:
        net, layer, meta = classifier(selected)
        processed = rgb.copy()
        if meta["view"] == "neutral":
            processed[~mask] = 128
        batch = tensor(processed[None])
        start = time.perf_counter()
        if operation == "explain":
            probabilities, maps = gradcam(net, layer, batch)
            cam = maps[0]
            heat = np.stack([cam, cam**2, 1-cam],axis=2)
            overlay = (.55 * processed + .45 * 255 * heat).astype("uint8")
            idx = int(probabilities.argmax())
            return {"label":LABELS[idx],"probability":float(probabilities[0,idx]),
                    "model":selected,"scope":"prediction","heat":data_image(Image.fromarray((255*heat).astype("uint8"))),
                    "overlay":data_image(Image.fromarray(overlay)),
                    "inside":float(cam[mask].sum()/cam.sum()) if cam.sum()>0 else None}
        with torch.no_grad():
            probs = net(batch).softmax(1)[0].numpy()
            duration = (time.perf_counter()-start)*1000
            comparison = {}
            for other in cnn_choices():
                if other == selected:
                    v = probs
                else:
                    alt, _, settings = classifier(other)
                    arr = rgb.copy()
                    if settings["view"] == "neutral":
                        arr[~mask] = 128
                    v = alt(tensor(arr[None])).softmax(1)[0].numpy()
                comparison[other] = dict(zip(LABELS,v.tolist()))
    return {"model":selected,"champion":selected,"label":LABELS[int(probs.argmax())],
            "scores":dict(zip(LABELS,probs.tolist())),"duration_ms":duration,"features":{},
            "review":bool(probs.max()<meta["manual_review_below"]),"comparison":comparison,
            "stages":{"view":data_image(Image.fromarray(rgb)),"mask":data_image(Image.fromarray(mask)),
                      "foreground":data_image(Image.fromarray(processed))}}


@app.get("/api/status")
def status(response: Response):
    response.headers.update(NO_STORE)
    try:
        name = roles()["champion"]
        classifier(name)
        return {"ready":True,"model":name,"champion":roles()["champion"]}
    except (OSError,ValueError,RuntimeError):
        return {"ready":False}


@app.get("/api/examples")
def list_examples(response: Response):
    response.headers.update(NO_STORE)
    try:
        return [{"id": i, "label": row["label"], "available": (CACHE/row["image"]).is_file()}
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
