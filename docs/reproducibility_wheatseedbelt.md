# Reproduce and verify GrainVision evidence

## Portable verification

Set up Python 3.11 as shown in the [README](../README.md). Run the publication inventory check, pytest, and the nested evidence verifier. The evidence verifier checks source joins, folds, saved probabilities and labels, metrics, uncertainty, and the saved SHAP checks without access to the original images.

The executable front end and both vetted model files are present. The frozen report values correspond to the saved predictions. Included MLflow metadata preserves both sets of run IDs, metric records, and registry versions. The SQLite archive uses a publication placeholder for its artifact root. Use the README restore command before starting MLflow. The restored runtime is local and ignored.

## Acquire local photos

The download command in the README obtains the eligible development subset from the official WheatSeedBelt archive. It validates source byte ranges, archive identity, capture CRCs, and image receipts. The full declared acquisition population can be acquired with `python -m scripts.acquire_expanded_wheatseedbelt --download`. That full acquisition transfers approximately 24.3 GB of compressed capture ranges from a clean machine. It retains resized captures and receipts, including those needed for the live demonstration.

The original research files are frozen. A fresh model fitting exercise requires a separate research workspace with the declared image cache, regenerated feature tables, review of duplicate candidates, and the preserved evaluation protocol. No fitting or feature regeneration is needed to launch GrainVision or to verify included results.

Use the [dataset audit](dataset_audit.md), [holdout protocol](evaluation_protocol_wheatseedbelt.md), and [nested technical review](nested_review.md) for the source identities, split definitions, and evaluation limitations.
