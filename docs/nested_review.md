# WheatSeedBelt independent technical review

**Local technical assessment PASS. Academic recommendation PARTIAL PASS.** This work supports supervised kernel appearance research within the released imaging setup. Independent lot, farm and device validation, an untouched evaluation cohort and instructor confirmation remain outside the verified evidence.

| Review item | Status | Evidence |
|---|---|---|
| Workspace and history | PASS | Isolated Desktop checkout on `v2/grain-quality`. Original folders, Ibrahim's commit, and the completed holdout checkpoint were preserved. |
| Population and availability | PASS | 40,420 published, 3,923 labeled in the official ZIP, 36,497 unlabeled in the publisher design. Access to the full unlabeled population was not verified. |
| Publisher allocation | PASS | 1,331 training, 485 validation, 2,107 test. The archive's Healthy and Unhealthy Test counts differ from the order shown in Table 1. |
| Sample selection | PASS | Excluded 352 related-accession and 246 alternate-belt observations. Fourteen mask boundary failures from 3,325 eligible. |
| Retained labels and utilization | PASS | 3,311 retained, including 1,064 Healthy, 1,606 Unhealthy and 641 FDK. Retained 84.40% of labeled and 99.58% of eligible captures. |
| Experiment A | PASS | 1,207 fitting observations in 12 groups, 2,104 benchmark observations in 20 groups. Champion 0.659 macro-F1 with 95% packet interval 0.615–0.698. Challenger 0.655, interval 0.608–0.700. |
| Experiment B allocation | PASS | Five outer folds, three inner folds, outer seed 153. All groups class supported, all 3,311 observed once in outer evaluation, and all 3,311 occur in training across outer folds. |
| Nested comparisons | PASS | Four primary supervised families and six logistic feature controls use common fold assignments. Fit and inference times, inner tuning, prediction hashes, confusion, per-class results and PR plots are saved. |
| Outer mean and SD | PASS | Majority 0.217 ± 0.025, logistic 0.675 ± 0.042, forest 0.656 ± 0.048, boosting 0.669 ± 0.052 macro-F1. |
| Pooled B evaluation | PASS | Majority 0.218, logistic 0.686, forest 0.666, boosting 0.679 macro-F1. Logistic weighted F1 0.682, accuracy 68.65%, balanced accuracy 0.722. |
| Statistical uncertainty | PASS | B logistic fixed-prediction packet interval 0.648–0.717. Cluster resampling does not capture model retraining uncertainty or remove shared-training dependence. |
| Shortcut controls | PASS | B background 0.363, position 0.367, shape 0.460, color 0.667, texture 0.532 and combined foreground 0.692 macro-F1. Diagnostic gains over the majority show remaining capture confounding. |
| Overfitting | PASS | Mean fit-to-outer macro-F1 gaps in B were 0.026 logistic, 0.133 forest and 0.126 boosting. |
| Learning curves and sufficiency | PARTIAL PASS | Matched outer tests and fixed logistic regularization yield 0.655 at eight groups and 0.673 at all outer fit groups. Fold SD remains about 0.04. Gains are modest and case mix matters. |
| Leakage | PASS | Existing image hashes and perceptual checks were retained. Group membership, fold class counts, complete OOF coverage, probabilities and tuning scope were checked from saved evidence. |
| Wider generalization | PARTIAL PASS | Prior benchmark exposure is explicit. Capture correlates, a single setup, imperfect appearance labels and limited packet diversity constrain interpretation. |
| Deployment lineage | PASS | Logistic holdout champion version 1 and boosting challenger version 2 remain bound to Experiment A. Streamlit loads the original champion by verified artifact SHA-256. |
| MLflow | PASS | 15 Experiment A and 11 Experiment B runs. Both experiment stores, registry paths, aliases and numbered versions were covered by a relocation check. |
| Explainability | PASS | Saved global evidence and live per-image signed probability contributions. Deployment demo additivity error at most 2.23 × 10⁻¹⁶. Numerical descriptors and reference sensitivity are discussed. |
| Working inference | PASS | Real development reference FDK predicted Unhealthy (41.5%), Unhealthy predicted Unhealthy (47.4%) and Healthy predicted Healthy (56.8%). Examples were selected by stable ID and reference class ahead of predictions. |
| Application QA | PASS | Seven navigation pages, eight genuine shareable captures, with private-pixel walkthrough views kept local. The tested dashboard probabilities matched the direct model on the captured example. |
| Automated tests | PASS | 18 local tests and independent saved-evidence verification. Absent private images cause contextual skips in a portable copy. |
| Submissions and evidence | PASS | Editable and PDF research paper, MLflow PDF, discussion guide, dataset showcase, repository draft, two evidence notebooks and both ZIPs. |
| Publishing and coursework | PENDING MANUAL ACTION | Mohamed will provide a new GitHub URL after independent review. Hosted CI, instructor confirmation and Moodle submission require actual completion. |

## Actual grouped allocations

| Outer fold | Fit records / groups | Evaluation records / groups | Inner fit / validation sample counts |
|---:|---:|---:|---|
| 1 | 2,679 / 26 | 632 / 6 | 1,828/851 · 1,726/953 · 1,804/875 |
| 2 | 2,624 / 26 | 687 / 6 | 1,808/816 · 1,649/975 · 1,791/833 |
| 3 | 2,632 / 25 | 679 / 7 | 1,788/844 · 1,708/924 · 1,768/864 |
| 4 | 2,649 / 25 | 662 / 7 | 1,714/935 · 1,833/816 · 1,751/898 |
| 5 | 2,660 / 26 | 651 / 6 | 1,919/741 · 1,599/1,061 · 1,802/858 |

Exact inner group assignments, counts and seeds are in `artifacts/nested/split_manifest.json`. The OOF result files permit recomputation without model fitting. The independent review ZIP carries source, manifests, predictions, reports, screenshots and audit records. Verified native models and SQLite are provided in the submission ZIP. A full photographic demonstration requires the local capture cache. Both ZIPs omit raw WheatSeedBelt images. Full replay requires the existing verified feature cache or acquisition of the source inputs.

See the [scientific scope](nested_wheatseedbelt.md) and [official Phase 2 evidence map](grading_checklist.md).
