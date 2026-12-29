# How GrainVision compares with existing research

Najafian and colleagues provide the directly relevant three-class comparison. They trained ten epochs using Adam, cross-entropy and validation F1 selection. Their test set contains 2,107 captures from 20 packets. Their supervised EfficientNet-B0 achieved higher accuracy and weighted F1 than their pseudo-labeled extension. The packet membership, exclusions, preprocessing and denominators differ from our frozen primary split. A difference of headline scores cannot establish an improvement.

## Detection of Fusarium Damaged Kernels in Wheat Using Deep Semi-Supervised Learning on a Novel WheatSeedBelt Dataset

Keyhan Najafian; Lingling Jin; H. Randy Kutcher; Mackenzie Hladun; Samuel Horovatin; Maria Alejandra Oviedo-Ludena; Sheila Maria Pereira de Andrade; Lipu Wang; Ian Stavness (2023). Table 2; supervised ResNet18 accuracy 65.21%; semi-supervised B0 66.35%, ResNet18 60.70%; scratch B0 41.53%. Our 32 accession groups and exclusions differ. Authors include repeat expert ratings; no matched superiority claim. [Publication](https://doi.org/10.1109/ICCVW60793.2023.00073)

## MobileNet-WDD: a lightweight deep learning image classification method for identifying defects in wheat grains

Yunzhao Ma; Wenyue Wang; Wenfu Wu; Yan Xu (2026). Tables 5 and 6 report 94.2% accuracy and 94.2% aggregate F1 with unspecified weighting. Section 3.2 reports 94.8% class-average F1. The 12,000 images were allocated 60/20/20. The authors use Grad-CAM and report 183 FPS versus 155 FPS for their baseline on an RTX 8000 system. Efficient deployment evidence is stronger than inference comparisons across devices. [Publication](https://doi.org/10.3389/fpls.2026.1882943)

## A Source-Aware Multi-Task Framework for Non-Destructive Source Identification and Appearance Quality Assessment of Wheat Kernels

Lixia Lei; Lu Zheng; Jialu Li; Qingchuan Zhang (2026). Appearance accuracy 93.2% and macro F1 0.921 across eight categories. Source macro F1 is 0.915, with ECE reduced from 0.043 to 0.018. The 162,100 paired kernels were split by 140/30/30 acquisition groups, with five repeated seeds and a separate combination-holdout analysis. Different target and data. Dual-view capture and source calibration go beyond our one-view inspection. [Publication](https://doi.org/10.3390/foods15224019)

## Determination of wheat kernels damaged by Fusarium head blight using monochromatic images of effective wavelengths from hyperspectral imaging coupled with an architecture self-search deep network

Lv Yipeng; Lv Wenbing; Han Kaixuan; Tao Wentao; Zheng Ling; Weng Shizhuang; Huang Linsheng (2022). Selected 941, 876 and 732 nm; 98.31% on prediction set. Specialized wavelength information and different ground truth prevent a diagnostic comparison. [Publication](https://doi.org/10.1016/j.foodcont.2022.108819)

## Identification of Fusarium damaged wheat kernels using image analysis

Ondřej Jirsa; Ivana Polišenská (2011). Color descriptors supported classification. Binary classes omit the difficult unhealthy non-FDK category. [Publication](https://doi.org/10.11118/actaun201159050125)

## An annotated grain kernel image database for visual quality inspection

Lei Fan; Yiwen Ding; Dongdong Fan; Yong Wu; Hongxia Chu; Maurice Pagnucco; Yang Song (2023). Samples collected across >20 regions in five countries. Wider geographic and cereal coverage; different labels from WheatSeedBelt. [Publication](https://doi.org/10.1038/s41597-023-02660-8)

## Deep Residual Learning for Image Recognition

Kaiming He; Xiangyu Zhang; Shaoqing Ren; Jian Sun (2016). Residual skip connections enable deep networks. Architecture source; no wheat comparison. [Publication](https://doi.org/10.1109/CVPR.2016.90)

## Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization

Ramprasaath R. Selvaraju; Michael Cogswell; Abhishek Das; Ramakrishna Vedantam; Devi Parikh; Dhruv Batra (2017). Weights feature channels using spatially averaged target gradients. No defect-region ground truth in WheatSeedBelt. [Publication](https://doi.org/10.1109/ICCV.2017.74)

## EfficientNet Rethinking Model Scaling for Convolutional Neural Networks

Mingxing Tan and Quoc Le (2019). Provides the EfficientNet-B0 architecture. The original ImageNet accuracy and compute comparisons address a different dataset and goal. [Publication](https://proceedings.mlr.press/v97/tan19a.html)

## Sanity Checks for Saliency Maps

Julius Adebayo, Justin Gilmer, Michael Muelly, Ian Goodfellow, Moritz Hardt and Been Kim (2018). Motivates our classifier-head randomization check. GrainVision randomizes the classification head and holds the target class fixed. It does not repeat all of the original paper's parameter and label randomization checks. [Publication](https://papers.nips.cc/paper_files/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html)

## Publisher test-set coverage

An identity join of archived Experiment A predictions to the official Test directory accounts for all 2,107 released IDs. The classical champion correctly classified 1451 of 2,104 accepted captures. Counting all three rejected captures as wrong or as correct places its descriptive full-denominator accuracy between 68.87% and 69.01%. The publisher reported 67.11% for supervised EfficientNet-B0. The two development cohorts, processing pipelines and prior exposure differ, and per-kernel predictions from the publisher were unavailable for pairing. This sensitivity check concerns only the archived classical model. The primary CNN results use 632 observations. See artifacts/research/publisher_benchmark_bridge.json.
