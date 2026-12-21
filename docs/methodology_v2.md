# Research methodology

Use the [declared evaluation protocol](evaluation_protocol_wheatseedbelt.md) to reproduce the accession-group design, feature comparison, model selection policy and one subsequent benchmark evaluation. The [data card](data_card.md) documents release and eligibility.

The extraction sequence reproduces verified archive captures at 550 × 375, identifies the dark mirror rim, segments the right-hand direct kernel using column-adaptive chroma, refines connected dark regions and applies component quality rules. Compare the retained coverage by source partition, class, accession packet, device and reason. The development-only visual checks do not contain ground-truth pixel masks.

Histogram gradient boosting and random forests have restricted capacity. The linear model fits its scaler inside each fold. Decide between raw-color and illumination-ratio descriptors with nested development folds. Fit background and position baselines for confounding diagnosis and keep those features outside model selection for deployment. Interpret out-of-fold metrics alongside within-fold performance and learning curves.

Preserve benchmark labels, identifiers, probabilities and decisions before computing metrics and uncertainty. The verification scripts validate image ID joins, metrics, grouped resamples, stored runs and registry model loads.
