# GrainVision wheat kernel appearance classification

GrainVision predicts FDK, Healthy and Unhealthy appearance from one WheatSeedBelt conveyor capture. The study compares Dummy Classifier, Logistic Regression, Random Forest, Histogram Gradient Boosting, ResNet18 and EfficientNet-B0. Both CNNs have standard and neutral-background arms. A separate background-only control measures acquisition sensitivity.

The validation-selected champion is ResNet18 neutral at **61.39% (388/632)**. The challenger is ResNet18 standard at **62.97% (398/632)**. EfficientNet-B0 standard achieved the highest observed standalone accuracy at **66.93% (423/632)**. All three scores are retrospective, from the same six previously examined accessions. Independent prospective validation on new accessions and capture conditions remains pending.

## Run the inspection app

Use Python 3.11 from the project root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-research.txt
./scripts/launch_grainvision.sh
```

Open http://127.0.0.1:8503. The production React build is included. The app serves the selected ResNet18 neutral checkpoint and displays Grad-CAM for that model’s predicted class. Upload a compatible single-kernel conveyor capture, inspect the three probabilities and review indication, then expand the processing and explanation views. The local gallery needs verified source images. Obtain the images from the [official dataset site](https://keyhannajafian.github.io/datasets/wheatseedbelt/). The publication excludes private captures and overlays.

To open the existing MLflow registry from the workspace, use `.venv/bin/mlflow ui --backend-store-uri "sqlite:///$PWD/tracking/tracking.sqlite" --host 127.0.0.1 --port 5003`. The `GrainVisionAppearance` aliases are champion version 1 and challenger version 2. On an extracted submission, first run `python -m scripts.restore_primary_tracking tracking`.

## Study and verification

- [Reproduction, data acquisition, MLflow and publication instructions](docs/reproduction.md)
- [Frozen experiment design](docs/experiment_plan.md)
- [Published research comparison](docs/literature_comparison.md)
- [Competitor advantage matrix](docs/competitor_advantages.md)
- [Measured research contributions](docs/research_contributions.md)
- [Validation-only fine-tuning follow-up](docs/fine_tuning_followup.md)
- [Independent results notebook](notebooks/grainvision_primary.ipynb)
- [Frozen model selection](artifacts/research/selection.json)
- [Final research report](reports/Grain_Quality_and_Seed_Grading.pdf)
- [Frozen scores and class confusion matrices](artifacts/research/evaluation.json)
- [Final scientific review](docs/final_review.md)

The earlier approximate 69% holdout accuracy and the publisher’s 67.11% supervised transfer result used different samples. This retrospective experiment does not establish external superiority. The outputs describe appearance and do not certify grade, food safety or toxin concentration.

New Giza University · Selected Topics · Mohamed Elgamily (202300465) and Ibrahim Shalaby (202301022). Wheat photograph by [Cynthla, CC0](https://commons.wikimedia.org/wiki/File:Wheat_on_filed.jpeg).
