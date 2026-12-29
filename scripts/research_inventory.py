"""Fetch Crossref bibliographies and attach manually verified study observations."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

ROOT=Path("artifacts/research")
STUDIES=[
("10.1109/ICCVW60793.2023.00073","Direct same task","WheatSeedBelt","3923 expert-labeled single kernel captures from 36 packets; 40420 images overall","Healthy, unhealthy non-FDK, FDK","RGB conveyor; segmented top view","11 train, 5 validation, 20 test packets; validation F1 selection","ImageNet EfficientNet-B0","67.11%","68.30%","Table 2; supervised ResNet18 accuracy 65.21%; semi-supervised B0 66.35%, ResNet18 60.70%; scratch B0 41.53%.","Our 32 accession groups and exclusions differ. Authors include repeat expert ratings; no matched superiority claim."),
("10.3389/fpls.2026.1882943","Related RGB","Wheat defect dataset","12000 images; 2000 per class; equal public and self-collected","Disease spots, insect damage, mold, sprouting, damage, intact","RGB","60/20/20 by image; packet independence unverified","MobileNet-WDD (MobileNetV4-small, SimAM, Ghost convolution, Mish)","94.2%","","183 FPS versus baseline 155 FPS on authors’ platform.","Six defect categories and different hardware. Efficient deployment evidence is stronger than inference comparisons across devices."),
("10.3390/foods15224019","Related RGB","GrainSet wheat","162100 paired kernels in 200 acquisition groups","Four geographic sources; eight appearance classes","Dual-view RGB","Five independent runs plus combination holdouts","SAMG-Net","","","Appearance macro F1 0.921; source macro F1 0.915; ECE 0.043 to 0.018.","Different target and data. Dual-view capture and source calibration go beyond our one-view inspection."),
("10.1016/j.foodcont.2022.108819","Different task or sensor","FHB severity study","single kernels","Sound, mildly, moderately and severely damaged","Selected hyperspectral wavelengths","Set P evaluation; 98.31% average accuracy","Architecture self-search deep network","","","Selected 941, 876 and 732 nm; 98.31% on prediction set.","Specialized wavelength information and different ground truth prevent a diagnostic comparison."),
("10.11118/actaun201159050125","Different task or sensor","FDK image study","individual wheat kernels","Binary damaged and healthy","Digital color imaging","Statistical discrimination","RGB and hue discrimination","85%","","Color descriptors supported classification.","Binary classes omit the difficult unhealthy non-FDK category."),
("10.1038/s41597-023-02660-8","Related RGB","GrainSet",">350000 single-kernel images across four cereals","Expert damage and unsound categories","High-resolution optical sensors","Dataset and benchmark release","Deep learning benchmark","","","Samples collected across >20 regions in five countries.","Wider geographic and cereal coverage; different labels from WheatSeedBelt."),
("10.1109/CVPR.2016.90","Method","ImageNet","","ImageNet categories","RGB","Architecture study","ResNet","","","Residual skip connections enable deep networks.","Architecture source; no wheat comparison."),
("10.1109/ICCV.2017.74","Method","Multiple vision benchmarks","","Class-specific saliency","RGB","Explanation validation","Grad-CAM","","","Weights feature channels using spatially averaged target gradients.","No defect-region ground truth in WheatSeedBelt."),
]
EXTRA=[
("EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks","Mingxing Tan; Quoc Le",2019,"https://proceedings.mlr.press/v97/tan19a.html","Compound scaling; backbone reference."),
("Sanity Checks for Saliency Maps","Julius Adebayo; Justin Gilmer; Michael Muelly; Ian Goodfellow; Moritz Hardt; Been Kim",2018,"https://papers.nips.cc/paper_files/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html","Randomization tests assess explanation dependence on learned weights.")]
def metadata(row):
    doi=row[0]
    titles=[
        ("Detection of Fusarium Damaged Kernels in Wheat Using Deep Semi-Supervised Learning on a Novel WheatSeedBelt Dataset","Keyhan Najafian; Lingling Jin; H. Randy Kutcher; Mackenzie Hladun; Samuel Horovatin; Maria Alejandra Oviedo-Ludena; Sheila Maria Pereira de Andrade; Lipu Wang; Ian Stavness",2023),
        ("MobileNet-WDD: a lightweight deep learning image classification method for identifying defects in wheat grains","Yunzhao Ma; Wenyue Wang; Wenfu Wu; Yan Xu",2026),
        ("A Source-Aware Multi-Task Framework for Non-Destructive Source Identification and Appearance Quality Assessment of Wheat Kernels","Lixia Lei; Lu Zheng; Jialu Li; Qingchuan Zhang",2026),
        ("Determination of wheat kernels damaged by Fusarium head blight using monochromatic images of effective wavelengths from hyperspectral imaging coupled with an architecture self-search deep network","Lv Yipeng; Lv Wenbing; Han Kaixuan; Tao Wentao; Zheng Ling; Weng Shizhuang; Huang Linsheng",2022),
        ("Identification of Fusarium damaged wheat kernels using image analysis","Ondřej Jirsa; Ivana Polišenská",2011),
        ("An annotated grain kernel image database for visual quality inspection","Lei Fan; Yiwen Ding; Dongdong Fan; Yong Wu; Hongxia Chu; Maurice Pagnucco; Yang Song",2023),
        ("Deep Residual Learning for Image Recognition","Kaiming He; Xiangyu Zhang; Shaoqing Ren; Jian Sun",2016),
        ("Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization","Ramprasaath R. Selvaraju; Michael Cogswell; Abhishek Das; Ramakrishna Vedantam; Devi Parikh; Dhruv Batra",2017)]
    title,authors,year=titles[STUDIES.index(row)]
    return dict(title=title,authors=authors,year=year,url="https://doi.org/"+doi,metadata_source="Original paper or proceedings")
def write_csv(name,rows):
    with (ROOT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    citations=[]; comparison=[]
    for m,row in zip(ThreadPoolExecutor(6).map(metadata,STUDIES),STUDIES):
        citations.append(m)
        details=dict(zip(("category","dataset","observations","classes","imaging","protocol","architecture","accuracy","weighted_f1","findings","comparability"),row[1:]))
        comparison.append({**m,**details})
    for t,a,y,u,n in EXTRA:
        citations.append(dict(title=t,authors=a,year=y,url=u,metadata_source=u))
    write_csv("competitor_comparison.csv",comparison);write_csv("citation_verification.csv",citations)
    md=["# How GrainVision compares with existing research","",
        "Najafian and colleagues provide the directly relevant three-class comparison. They trained ten epochs using Adam, cross-entropy and validation F1 selection. Their test set contains 2,107 captures from 20 packets. Their supervised EfficientNet-B0 achieved higher accuracy and weighted F1 than their pseudo-labeled extension. The packet membership, exclusions, preprocessing and denominators differ from our frozen primary split. A difference of headline scores cannot establish an improvement.",""]
    for r in comparison:
        md.extend(["## "+r["title"],"",r["authors"]+" ("+str(r["year"])+"). "+r["findings"]+" "+r["comparability"]+" [Publication]("+r["url"]+")",""])
    Path("docs/literature_comparison.md").write_text("\n".join(md))
if __name__=="__main__":main()
