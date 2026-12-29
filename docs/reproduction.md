# Reproducing the packet-held study

Use Python 3.11 and the project root as the working directory. The original measurements used an Intel Mac, PyTorch 2.2.2, torchvision 0.17.2, two intra-op CPU threads, ImageNet-1K V1 weights and seed 42. No model selection uses evaluation outputs. The main scientific records are under `artifacts/research`. The published tree omits private captures, crops, raw overlays and Python environments.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-research.txt
python -m pip check
python -m pytest tests/test_primary.py -q
./scripts/launch_grainvision.sh
```

Open http://127.0.0.1:8503. The bundled frontend works without Node. For a new frontend build use Node 22.12 or newer, then run `npm --prefix frontend ci` and `npm --prefix frontend run build`.

## Data and fitting

Use the labeled archive linked by the [dataset authors](https://keyhannajafian.github.io/datasets/wheatseedbelt/). The range downloader checks the expected release identity and member integrity. Internet access and sufficient disk space are required. Both original publisher development and test captures are needed to assemble the frozen retrospective cohort.

```sh
python -m scripts.acquire_expanded_wheatseedbelt --download --cohort development
python -m scripts.acquire_expanded_wheatseedbelt --download --cohort benchmark
python -m scripts.prepare_primary .v2/expanded-study/images
```

The preparation command checks each accepted PNG digest against its record, segments the direct view and writes private matched RGB/mask crops. Reproduction requires the exact 3,311 accepted IDs. To replay fitting, use an independent copy, move `artifacts/research/runs` and `selection.json` into a local backup, and retain the original published evidence. Training skips completed arms. Torchvision retrieves the official ImageNet weights when they are absent from `private/torch`. Training uses square-root inverse-frequency loss weights calculated from the training set, horizontal flips and validation-based stopping. Evaluation reuses persisted predictions for unchanged checkpoints.

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m scripts.train_primary
python -m scripts.evaluate_primary
python -m scripts.explanation_audit
python -m scripts.research_figures
python -m scripts.track_primary
python -m scripts.evidence_notebook
```

## MLflow

In the original workspace, use the existing `tracking/tracking.sqlite` and logged artifacts. The `GrainVisionAppearance` registry contains champion version 1 (ResNet18 neutral) and challenger version 2 (ResNet18 standard). The tracking importer is available to reconstruct a local store from frozen evidence if the database is unavailable. To view the existing experiment locally, run the following command at the project root.

```sh
.venv/bin/mlflow ui --backend-store-uri "sqlite:///$PWD/tracking/tracking.sqlite" --host 127.0.0.1 --port 5003
```

## Detached submission and local publication

The submission and review archives contain a detached tracking snapshot with the original nine run IDs and both registered model versions. After extraction, enter the project directory and run `python -m scripts.restore_primary_tracking tracking` before starting MLflow. The restore command rewrites local artifact locations in the extracted copy. Use `python -m scripts.verify_publication_inventory` to verify the standalone publication tree. The GitHub publication directory is prepared locally.

## Final verification and development follow-up

Verify all nine primary checkpoint digests and recompute the metrics, per-class scores and acceptance coverage from the frozen prediction files.

```sh
python -m scripts.verify_frozen_results
python -m pytest -q
```

The bounded follow-up uses development groups only. Its protocol, validation probabilities, diagnostic maps and checkpoint hashes are under `docs/fine_tuning_followup.md` and `artifacts/research/fine_tuning_followup/`. To replay without replacing the published results, use `python -m scripts.fine_tuning_followup --output private/followup-replay` after acquiring the verified captures and receipts with the development and benchmark downloader commands above. Use `--capture-cache` if the verified files are under a different path. The exact raw identities of re-derived development inputs are flagged in the follow-up manifest, which remains the replay authority. For other captures without a cached crop, the historical PNG checksum must match. The detached archives also include its tracked runs in a file store. From the extracted project's root, with the primary MLflow UI already using port 5003, run the following in another terminal.

```sh
python -m scripts.restore_followup_tracking tracking/followup
mlflow ui --backend-store-uri "file://$PWD/tracking/followup" --host 127.0.0.1 --port 5004
```
