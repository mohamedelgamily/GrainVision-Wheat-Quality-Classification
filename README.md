# GrainVision · Wheat Quality Classification

GrainVision is a local WheatSeedBelt inspection application from Mohamed Elgamily and Ibrahim Shalaby, New Giza University. A React and TypeScript interface calls a FastAPI service for image validation, kernel segmentation, classification, and probability-space SHAP explanations.

![GrainVision inspection workspace](artifacts/grainvision/01_main.png)

## Quick start

Use Python 3.11 and run these commands from the publication directory.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-v2.txt -c requirements-v2-lock.txt
./scripts/launch_grainvision.sh
```

Open `http://127.0.0.1:8502`. The supplied frontend build starts without Node.js. To rebuild from source, install Node.js 22.12 or later and run `npm --prefix frontend ci`, then `npm --prefix frontend run build`. Stop the service with Ctrl+C. If port 8502 is occupied, use `GRAINVISION_PORT=8503 ./scripts/launch_grainvision.sh`.

Upload a compatible single-kernel JPEG or PNG conveyor capture. Analyze the image, then open the processing or explanation panel. The application loads the included checksum-verified Experiment A logistic regression champion, registry version 1. The validated scope is the WheatSeedBelt imaging setup. Predictions describe visual appearance. Food safety, confirmed disease, operational grading, and other imaging setups require independent evidence.

## Get the demonstration images

Acquire the images from the [official WheatSeedBelt release](https://binfo.usask.ca/Projects/WheatSeedBelt/WHEATSEEDBELT.zip). The gallery requires locally acquired, hash-verified development captures in `.v2/expanded-study/images/`. From the project root, use:

```sh
python -m scripts.acquire_expanded_wheatseedbelt --download --cohort development
```

The command streams the eligible development subset from the official archive, validates source records, and stores resized captures and receipts in the ignored cache. It may take time. The gallery works after the required captures are present. Kernel-image uploads and offline evidence verification work without the gallery cache.

## Verify the published results

```sh
python -m scripts.verify_publication_inventory
python -m pip check
python -m pytest tests/v2 -q
python -m scripts.verify_nested_study
```

The archived-fixture and image-dependent tests skip when their local inputs are absent. The evidence verifier reproduces the published metrics from saved predictions without training or acquiring images.

- Experiment A used an accession-disjoint packet holdout. Logistic regression achieved **0.659 macro-F1** on 2,104 accepted inputs from 20 previously evaluated groups.
- Experiment B used five outer grouped folds over 3,311 retained observations. Logistic regression achieved **0.686 pooled out-of-fold macro-F1**. This was an exploratory analysis on previously studied groups.

See the [dataset and provenance](docs/nested_wheatseedbelt.md), [dataset audit](docs/dataset_audit.md), [technical review](docs/nested_review.md), [application walkthrough](docs/grainvision.md), and [reproducibility guide](docs/reproducibility_wheatseedbelt.md). The executed notebooks cover [Experiment A](notebooks/09_wheatseedbelt_appearance.ipynb) and [Experiment B](notebooks/10_wheatseedbelt_grouped_evaluation.ipynb). The [WheatSeedBelt paper](https://doi.org/10.1109/ICCVW60793.2023.00073) describes the dataset and labels.

## Optional local MLflow dashboard

```sh
python -m scripts.expanded_runtime restore native_runtime restored_runtime
mlflow server --backend-store-uri "sqlite:///$PWD/restored_runtime/tracking.sqlite" \
  --default-artifact-root "file://$PWD/restored_runtime/artifacts" \
  --no-serve-artifacts --host 127.0.0.1 --port 5002 --workers 2
```

Open `http://127.0.0.1:5002`. Run the restore once per destination and start the server from the publication root. The restore verifies and relocates the archived registry and both experiments. The existing destination can be reused on later launches.

See the [complete directory listing](DIRECTORY_TREE.txt) and [publication checksums](SHA256SUMS.json). [Publication provenance](docs/publication_provenance.json) identifies the source archive and implementation revision. The cover photograph by Cynthla is [CC0 on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Wheat_on_filed.jpeg). The NGU mark identifies the academic affiliation. WheatSeedBelt photographs remain in the local verified cache.
