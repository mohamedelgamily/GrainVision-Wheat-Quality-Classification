# WheatSeedBelt data card

**Release.** Author-linked labeled archive, 28,685,195,665 bytes, last modified 2023-08-11, ETag `"64d6accc-6adc55991"`. The code repository is MIT-licensed. An image-specific redistribution license was not verified, so source images and mask-review imagery stay local.

**Observation and target.** One RGB capture contains a direct view and a mirror view of the same reported wheat kernel. Experts visually assigned Healthy, Unhealthy, and FDK. The archive CSV uses codes 2, 1 and 0 respectively. Inter-rater variability was reported in the original study. These are appearance labels.

| Cohort before mask processing | Healthy | Unhealthy | FDK | Total |
|---|---:|---:|---:|---:|
| Eligible development | 183 | 636 | 399 | 1,218 |
| Eligible benchmark | 883 | 976 | 248 | 2,107 |
| Eligible total | 1,066 | 1,612 | 647 | 3,325 |

**Cohort.** 3,923 image IDs match the publication’s labeled release. Exclude 246 alternate-belt captures and 352 development records sharing a benchmark accession prefix. Retain all remaining eligible records for acquisition. The two views count once. Previously scored images and their accession groups remain part of benchmark provenance in the historical evidence. The new retrospective comparison reuses eligible observations under the [frozen research protocol](experiment_plan.md).

**Intended use.** Packet-aware research on appearance labels from the same conveyor capture system. Packet names establish grouping within the study. Facility, harvest, true chemical composition, pathogen confirmation, viability, and commercial grade are outside this evaluation.

**Archive and publication.** https://binfo.usask.ca/Projects/WheatSeedBelt/WHEATSEEDBELT.zip
https://doi.org/10.1109/ICCVW60793.2023.00073

### Publisher table discrepancy

The full released Test CSV and ZIP member paths agree sample by sample. Both give 883 Healthy, 976 Unhealthy and 248 FDK for Test. The author's paper gives 976 Healthy and 883 Unhealthy in Table 1. The official CSV and member paths define this study's record-level labels. The training and validation class totals agree with the paper before eligibility exclusions. [WheatSeedBelt publication](https://doi.org/10.1109/ICCVW60793.2023.00073)

## Complete released population and complementary nested analysis

The annotated ZIP has 3,923 image members. The published population includes 36,497 further unlabeled images. Access to the complete unlabeled collection was not verified. The project uses 84.40% of the labeled set across the two evaluation designs. All 3,311 retained images contribute to training across Experiment B's outer folds and are each evaluated once. Experiment A fit 1,207 images. Both analyses use the verified common-belt image population. See [the dataset scope and scientific justification](nested_wheatseedbelt.md).
