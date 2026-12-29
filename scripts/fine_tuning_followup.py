"""Run the two development-only configurations in docs/fine_tuning_followup.md."""

import argparse
import json
import os
import time
from hashlib import sha256
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from PIL import Image

from scripts.evaluate_primary import gradcam
from scripts.prepare_primary import crop

from scripts.train_primary import ROOT, RUNS, SEED, network, scores, targets, tensor

OUT = ROOT / "fine_tuning_followup"
FROZEN_MANIFEST = OUT / "development_ids.csv"


def development_inputs(rows, recoveries, capture_cache):
    result = []
    for row in rows.itertuples():
        if row.sample_id in recoveries:
            capture = capture_cache / row.image
            if not capture.is_file():
                capture = Path("private/recovered-captures") / row.image
            receipt = json.loads(capture.with_suffix(".json").read_text())
            if (receipt["raw_sha256"] != row.raw_sha256 or receipt["member"] != row.member
                    or receipt["archive_crc32"] != row.archive_crc32
                    or receipt["png_sha256"] != sha256(capture.read_bytes()).hexdigest()):
                raise ValueError(f"Development recovery mismatch: {row.sample_id}")
            with Image.open(capture) as image:
                rgb, mask = crop(image)
            rgb = rgb.copy()
        else:
            saved_crop = Path("private/crops") / (row.image + ".npz")
            if saved_crop.is_file() and not getattr(saved_crop.stat(), "st_flags", 0) & 0x40000000:
                with np.load(saved_crop) as data:
                    rgb, mask = data["rgb"], data["mask"]
            else:
                capture = capture_cache / row.image
                if sha256(capture.read_bytes()).hexdigest() != row.png_sha256:
                    raise ValueError(f"Historical PNG checksum mismatch: {row.sample_id}")
                with Image.open(capture) as image:
                    rgb, mask = crop(image)
                rgb = rgb.copy()
        if rgb.shape != (96, 96, 3) or mask.shape != (96, 96) or not mask.any():
            raise ValueError(f"Invalid development crop: {row.sample_id}")
        rgb[~mask] = 128
        result.append(rgb)
    return np.stack(result)


def train(model_name, train_rows, validation_rows, x, v):
    path = OUT / model_name
    path.mkdir(parents=True, exist_ok=True)
    if (path / "completed.json").exists():
        return
    start = time.monotonic()
    torch.manual_seed(SEED)
    baseline_path = RUNS / model_name
    baseline = json.loads((baseline_path / "completed.json").read_text())
    arch = baseline["architecture"]
    model, layer, head = network(arch)
    model.load_state_dict(torch.load(baseline_path / "model.pt", map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)
    stage = model.layer4 if arch == "resnet18" else model.features[-4:]
    stage.requires_grad_(True)
    head.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [{"params": stage.parameters(), "lr": 1e-5}, {"params": head.parameters(), "lr": 3e-5}],
        weight_decay=.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
    y = torch.from_numpy(targets(train_rows))
    vy = targets(validation_rows)
    loss_fn = nn.CrossEntropyLoss(weight=torch.bincount(y).float().rsqrt())
    history = []
    best = None
    validation = tensor(v).split(32)

    with torch.inference_mode():
        starting_prediction = torch.cat([model(batch) for batch in validation]).argmax(1).numpy()
    starting = scores(vy, starting_prediction)
    if abs(starting["macro_f1"] - baseline["macro_f1"]) > .005:
        raise ValueError(f"Recovered validation inputs shift starting macro F1 by more than 0.005: {starting}")

    for epoch in range(1, 5):
        losses = []
        for ids in torch.randperm(len(y)).split(32):
            batch = tensor(x[ids.numpy()])
            batch[::2] = batch[::2].flip([-1])
            loss = loss_fn(model(batch), y[ids])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        with torch.inference_mode():
            logits = torch.cat([model(batch) for batch in validation])
            probabilities = logits.softmax(1).numpy()
            predicted = probabilities.argmax(1)
            validation_loss = loss_fn(logits, torch.from_numpy(vy)).item()
        row = dict(epoch=epoch, training_loss=float(np.mean(losses)), validation_loss=validation_loss,
                   **scores(vy, predicted))
        history.append(row)
        pd.DataFrame(history).to_csv(path / "curves.csv", index=False)
        ranking = lambda entry: tuple(entry[key] for key in ("macro_f1", "fdk_recall", "accuracy"))
        if best is None or ranking(row) > ranking(best):
            best = row
            torch.save(model.state_dict(), path / "model.pt.tmp")
            os.replace(path / "model.pt.tmp", path / "model.pt")
            table = validation_rows[["sample_id", "group", "label"]].copy()
            table[["FDK", "Healthy", "Unhealthy"]] = probabilities
            table.to_csv(path / "validation.csv", index=False)
            np.savetxt(path / "confusion.csv", confusion_matrix(vy, predicted, labels=[0, 1, 2]),
                       delimiter=",", fmt="%d")
        print(model_name, row, flush=True)
        if epoch - best["epoch"] >= 2:
            break

    model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
    timings = []
    with torch.inference_mode():
        for item in tensor(v[:24]).split(1):
            tick = time.perf_counter()
            model(item)
            timings.append(1000 * (time.perf_counter() - tick))
    demo = np.array([np.flatnonzero(vy == label)[0] for label in range(3)])
    cam_prob, cams = gradcam(model, layer, tensor(v[demo]))
    np.savez_compressed(path / "validation_gradcam.npz", maps=cams, probabilities=cam_prob,
                        sample_ids=validation_rows.iloc[demo].sample_id.to_numpy(dtype=str))
    result = dict(architecture=arch, baseline_macro_f1=starting["macro_f1"],
                  baseline_fdk_recall=starting["fdk_recall"],
                  frozen_baseline_macro_f1=baseline["macro_f1"],
                  warm_forward_median_ms=float(np.median(timings)),
                  checkpoint_sha256=sha256((path / "model.pt").read_bytes()).hexdigest(), trainable_parameters=sum(
                      p.numel() for p in model.parameters() if p.requires_grad),
                  epoch_count=len(history), best=best, elapsed_seconds=time.monotonic() - start,
                  promising=(best["macro_f1"] >= starting["macro_f1"] + .010
                             and best["fdk_recall"] >= starting["fdk_recall"]))
    (path / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_params(dict(architecture=arch, view="neutral", assessment="validation_only",
                               seed=SEED, learning_rate_backbone=1e-5, learning_rate_head=3e-5,
                               weight_decay=.01, batch_size=32, max_epochs=4,
                               trainable_parameters=result["trainable_parameters"]))
        for row in history:
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=row["epoch"])
        mlflow.log_metrics({"best_validation_macro_f1": best["macro_f1"],
                            "best_validation_fdk_recall": best["fdk_recall"],
                            "elapsed_seconds": result["elapsed_seconds"],
                            "warm_forward_median_ms": result["warm_forward_median_ms"]})
        mlflow.log_artifact(str(OUT / "development_ids.csv"))
        mlflow.log_artifact("docs/fine_tuning_followup.md")
        mlflow.log_artifacts(str(path))
        result["mlflow_run_id"] = run.info.run_id
    (path / "completed.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-cache", type=Path, default=Path(".v2/expanded-study/images"))
    parser.add_argument("--output", type=Path, default=OUT)
    options = parser.parse_args()
    OUT = options.output
    torch.set_num_threads(2)
    cohort = pd.read_csv(ROOT / "cohort.csv")
    train_rows = cohort[cohort.partition == "train"]
    validation_rows = cohort[cohort.partition == "validation"]
    development = pd.concat([train_rows, validation_rows])
    recovery_path = Path("private/development_crop_recovery.json")
    recovery = json.loads(recovery_path.read_text()) if recovery_path.is_file() else {"errors": []}
    recovered_ids = {sample_id for sample_id, _ in recovery["errors"]}
    if FROZEN_MANIFEST.is_file():
        frozen = pd.read_csv(FROZEN_MANIFEST)
        recovered_ids = set(frozen.loc[frozen.rederived_from_raw, "sample_id"])
    x = development_inputs(train_rows, recovered_ids, options.capture_cache)
    v = development_inputs(validation_rows, recovered_ids, options.capture_cache)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = development[["sample_id", "group", "label", "partition", "raw_sha256"]].copy()
    manifest["rederived_from_raw"] = manifest.sample_id.isin(recovered_ids)
    manifest.to_csv(OUT / "development_ids.csv", index=False)
    mlflow.set_tracking_uri((Path("private") / "fine_tuning_tracking").resolve().as_uri())
    mlflow.set_experiment("GrainVision validation-only fine-tuning follow-up")
    for model_name in ("resnet18_neutral", "efficientnet_b0_neutral"):
        train(model_name, train_rows, validation_rows, x, v)


if __name__ == "__main__":
    main()
