# Academic rubric evidence

| Brief criterion | Evidence | Assessment |
|---|---|---|
| Audit and split before fitting | Cohort CSV, prior source hashes, exact unique hashes, accession partitions and duplicate reviews | Verified on the retained release |
| Baseline and main models | Four classical families and four matched CNN arms | Each used the same held groups |
| Fair evaluation | Predictions by ID, group confusion matrices, bootstrap differences | Six previously studied groups limit external inference |
| MLflow tracking and registry | Nine runs, per-epoch curves, evaluation metrics and two reloadable numbered aliases | Locally verified |
| Explainability | Class-specific Grad-CAM, mass by mask, background swap and classifier-head randomization | No defect-region annotations |
| Executed notebooks, code and tests | Research notebook, reproducible scripts, compiled frontend and tests | Local verification |
| Report and discussion | Branded editable and PDF report, competitor inventory, discussion and demonstration guides | Prepared for human review |
| GitHub and contribution history | Existing authorized repository preserved; separate clean publication tree | New work unpublished; hosted CI and instructor review pending |

The official brief requires instructor confirmation if the registered dataset changed. Instructor approval, individual oral performance, submission and awarded marks must be determined by the course staff.

## Teaching assistant feedback

| Requested criterion | Final evidence |
|---|---|
| More relevant publications | Ten verified records in `artifacts/research/citation_verification.csv` and the detailed competitor inventory |
| Detailed comparison | Report's comparative analysis and `docs/competitor_advantages.md` |
| Identify differences and measured advantages | Same-kernel model comparisons, FDK trade-off, matched background experiment and one-view workflow |
| Two deep models | ImageNet ResNet18 and EfficientNet-B0 with two primary views each and a bounded development follow-up |
| Grad-CAM | Live CNN explanations, quantitative mask comparison and randomization checks |
| Better classification results | Standard EfficientNet-B0 led retrospective accuracy at 66.93% versus 60.76% for logistic regression. The validation-selected ResNet18 neutral and standard models scored 61.39% and 62.97%. The 75–80% target remains unmet. |
