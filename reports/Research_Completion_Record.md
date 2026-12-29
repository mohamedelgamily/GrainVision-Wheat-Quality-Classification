# GrainVision research completion record

**Academic recommendation: PARTIAL PASS.** The implementation supports an independently reviewable appearance-classification study. The 75–80% target was missed. Prior exposure and a single imaging system constrain inference. No cross-paper predictive superiority was demonstrated.

## Active standalone model roles

The validation-selected champion is ResNet18 neutral at **61.39% (388/632)**. The challenger is ResNet18 standard at **62.97% (398/632)**. EfficientNet-B0 standard achieved the highest observed standalone accuracy at **66.93% (423/632)**. All three scores are retrospective, from the same six previously examined accessions. Independent prospective validation on new accessions and capture conditions remains pending.

## Population and split

The authors describe 40,420 captures. The archived supervised population comprises 3,923 expert-labeled kernels. The remaining 36,497 did not enter supervised fitting. Shared accession prefixes excluded 352 records, alternate belt conditions excluded 246, and segmentation rejected 14 of 3,325 eligible kernels. Exact raw and PNG hashes are unique among the 3,311 retained observations. Historical perceptual-neighbor reviews accompany the submission. Access to the complete unlabeled collection and its quality control were unverified.

|Partition|Groups|FDK|Healthy|Unhealthy|Total|
|---|---:|---:|---:|---:|---:|
|train|17|265|784|779|1828|
|validation|9|210|147|494|851|
|evaluation|6|166|133|333|632|

## Predictive and computational results

Each row uses 632 kernels from six evaluation groups. Macro F1 intervals resample complete groups. Timing is median warm single-item forward inference on 24 development samples. RSS is resident process memory after inference. The native model files, per-class precision, recall and F1, count and normalized confusion matrices, group results and bound prediction CSVs are in artifacts/research.

|Model|Val F1|Accuracy|Macro F1 (95% interval)|Weighted F1|Balanced accuracy|FDK recall|Macro AUC|Fit + val s|Median ms|Model MB|RSS MB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|resnet18_neutral|0.676|61.39%|0.610 (0.460–0.685)|0.615|0.631|0.512|0.802|84.9|26.13|44.789|418.6|
|resnet18_standard|0.666|62.97%|0.621 (0.465–0.692)|0.632|0.627|0.608|0.804|112.1|22.84|44.789|417.9|
|efficientnet_b0_neutral|0.654|59.5%|0.575 (0.457–0.648)|0.595|0.573|0.536|0.761|57.0|19.15|16.339|373.4|
|efficientnet_b0_standard|0.647|66.93%|0.646 (0.549–0.686)|0.666|0.634|0.578|0.811|59.5|28.05|16.339|372.6|
|logistic|0.604|60.8%|0.609 (0.509–0.633)|0.595|0.676|0.928|0.835|0.4|2.01|0.002|329.9|
|forest|0.603|61.4%|0.613 (0.526–0.662)|0.611|0.655|0.813|0.813|1.4|51.52|2.096|362.9|
|boosting|0.603|61.7%|0.614 (0.520–0.661)|0.619|0.637|0.657|0.807|1.3|10.94|0.244|294.6|
|majority|0.098|21.0%|0.116 (0.048–0.168)|0.073|0.333|0.000|0.500|0.0|0.11|0.001|350.6|
|background_control|0.297|33.1%|0.327 (0.238–0.390)|0.337|0.363|0.307|0.516|0.1|2.15|0.001|351.2|

## Training and interpretation

The four CNN arms used torchvision ImageNet-1K V1 weights and matched 96×96 crops. The standard and gray-neutralized views share the same mask geometry. Head training used cached real image embeddings, a training-only flip, inverse-square-root frequency weights, AdamW at 0.003, cosine decay, batch size 64 and validation stopping. One final block epoch used 0.0001 and batch size 32. None improved validation macro F1, so all four frozen primary CNNs retained ImageNet convolutional weights and their trained linear heads. Seed 42, two CPU threads. CUDA and MPS were unavailable. The class order is FDK, Healthy and Unhealthy.

|CNN arm|Selected epoch|Fit macro F1|Validation macro F1|Mean Grad-CAM mass inside mask|Mean mask area|Mean background-swap TV|
|---|---:|---:|---:|---:|---:|---:|
|resnet18_neutral|8|0.771|0.676|0.299|0.216|0.254|
|resnet18_standard|5|0.747|0.666|0.274|0.216|0.311|
|efficientnet_b0_neutral|2|0.730|0.654|0.269|0.216|0.394|
|efficientnet_b0_standard|2|0.750|0.647|0.276|0.216|0.304|

Neutral ResNet18 led validation. Its retrospective accuracy was 61.39%, and it accepted 47.9% of observations under the validation-derived cutoff of 0.693. Accepted accuracy fell to 68.3%. The champion called four reference FDK cases Healthy and 77 Unhealthy; 27 reference Healthy cases were called Unhealthy. Boosting showed the largest training-to-validation macro F1 gap (0.397). The Grad-CAM classifier-head randomization check returned a median rank correlation of 0.543 for eight defined champion pairs out of 18; other pairs contained constant maps. Neither activation mass nor a color overlay establishes the location of a lesion.

## Final evaluation by class

Values are precision / recall / F1. Each model was evaluated against 166 FDK, 133 Healthy and 333 Unhealthy references.

| Model | FDK | Healthy | Unhealthy |
|---|---|---|---|
| resnet18_neutral | 0.739/0.512/0.605 | 0.486/0.782/0.599 | 0.657/0.598/0.626 |
| resnet18_standard | 0.692/0.608/0.647 | 0.509/0.632/0.564 | 0.664/0.640/0.651 |
| efficientnet_b0_neutral | 0.593/0.536/0.563 | 0.511/0.534/0.522 | 0.630/0.649/0.639 |
| efficientnet_b0_standard | 0.681/0.578/0.625 | 0.633/0.571/0.601 | 0.677/0.754/0.713 |
| logistic | 0.515/0.928/0.662 | 0.552/0.684/0.611 | 0.827/0.417/0.555 |
| forest | 0.603/0.813/0.692 | 0.483/0.654/0.556 | 0.728/0.498/0.592 |
| boosting | 0.623/0.657/0.639 | 0.497/0.684/0.576 | 0.693/0.571/0.626 |
| majority | 0.000/0.000/0.000 | 0.210/1.000/0.348 | 0.000/0.000/0.000 |
| background_control | 0.231/0.307/0.264 | 0.268/0.511/0.351 | 0.573/0.270/0.367 |

## Validation-only performance follow-up

A lower-rate, deeper adaptation was specified before training. Both arms used the original 1,828 training and 851 validation IDs. Fine-tuning used the final ResNet residual stage or the last four EfficientNet feature stages, fixed batch-normalization statistics, AdamW with separate backbone and head learning rates of 0.00001 and 0.00003, cosine decay, seed 42, and at most four epochs. The promise rule required at least +0.010 validation macro F1 and no drop in FDK recall.

Of 250 offloaded development crops, 193 were rebuilt from local checksum-matching captures and 43 from official captures that matched both SHA-256 digests. The 14 remaining raw archive members matched the frozen raw digest but their reconstructed PNG encoding differed. They were used only for this follow-up, with the starting checkpoints rescored on the same reconstructed inputs. Evaluation groups did not enter follow-up training, selection or scoring.

| Architecture | Starting macro F1 | Best follow-up macro F1 | Starting FDK recall | Best FDK recall | Epochs attempted | Trainable parameters | Promising |
|---|---:|---:|---:|---:|---:|---:|---|
| efficientnet_b0 | 0.6540 | 0.6404 | 0.6667 | 0.7810 | 4 | 3,702,731 | No |
| resnet18 | 0.6759 | 0.6541 | 0.6238 | 0.7429 | 3 | 8,395,267 | No |

The primary model roles, registered versions and evaluation results belong to the frozen packet-held comparison. The follow-up evidence is under artifacts/research/fine_tuning_followup/. Its original MLflow runs are in tracking/followup/ in each archive, with checkpoints, metric histories and the recorded validation input identity manifest.

## What the comparative evidence establishes

| Comparator | Published result | GrainVision result | Measured difference and comparability | Demonstrated strength | Competitor strength and limitation | Evidence |
|---|---|---|---|---|---|---|
| Najafian et al., WheatSeedBelt | 67.11% accuracy, 68.30% weighted F1 for supervised EfficientNet-B0 | Champion 61.39%, 61.5% weighted F1 on 632 held-group cases | Different partitions and population; the accuracy contrast is descriptive only | Matched classical/CNN predictions, validation-frozen roles and explicit background perturbations on our population | Original includes 2,107 test observations, three raters on a subset and a pseudo-labeling experiment | Original Table 2 in the literature inventory; research/evaluation.json |
| Ma et al., MobileNet-WDD | 94.2% on six defect categories, 183 FPS on the authors’ system | Median champion single-item CPU inference 26.13 ms | Throughput and latency use different hardware, tasks and batch conditions | A locally reproducible CPU measurement and review interface | Their lightweight architecture has direct efficiency ablations. No demonstrated speed advantage over it | research/latency_memory.csv |
| Lei et al., SAMG-Net | 0.921 quality macro F1 across eight categories | 0.610 macro F1 across three categories | Different labels and cohort | One direct RGB view supports live inspection on the released conveyor setup | Dual-view data from 162,100 kernels and 200 acquisition groups, plus calibration analysis | research/competitor_comparison.csv |
| Lv et al., hyperspectral severity | 98.31% average prediction-set accuracy | 61.39% for three visible appearance labels | Four severity classes with selected spectral bands | Uses conventional RGB already available in the release | Their system measures spectral information unavailable in a photograph. No comparative cost or diagnostic accuracy study | research/citation_verification.csv |
| Jirsa and Polišenská | 85% in binary color-based discrimination | 92.8% FDK recall for our classical logistic arm, 51.2% for the champion | Recall and accuracy measure different quantities; non-FDK damage is a separate class here | The third reference class explicitly tests confusion between damaged appearances | Their binary study evaluates color discrimination. No matched three-class comparator | research/evaluation.json |
| Matched internal EfficientNet-B0 arms | No cross-paper claim | Standard 0.646 vs neutral 0.575 macro F1 | Standard minus neutral +0.072, paired 95% group interval +0.024 to +0.127 | Keeping the observed background improved this particular model's held-group macro F1 | This does not prove that background information is biologically meaningful. Six previously exposed evaluation groups | research/paired_comparisons.csv |

Standard EfficientNet-B0 improved on logistic regression by 6.17 accuracy points and 0.0371 macro F1. The paired 95% group interval for the macro F1 difference was +0.0069 to +0.0727. Logistic regression recovered 154 FDK cases versus 96 for standard EfficientNet-B0 and 85 for the champion. The evidence supports an overall accuracy versus FDK sensitivity trade-off within the retained cohort.

Evidence paths in this table are relative to artifacts/. Publication links and verified bibliographies are in literature_comparison.md and artifacts/research/citation_verification.csv.


## Verification and deliverables

The nine runs and two registered aliases belong to an isolated MLflow experiment. Version 1 is the neutral ResNet18 champion, and version 2 is standard ResNet18. Both use validation selection. The strongest held-group macro F1 is 0.646 from standard EfficientNet-B0. The earlier approximate 69% benchmark accuracy used a different partition.

The final standalone verification reads the frozen prediction files, checks the registered aliases and exercises live prediction and Grad-CAM. The release includes the executed primary notebook, competitor and citation records, and the standalone reports. The primary model does not have prospective validation on independent accessions.
