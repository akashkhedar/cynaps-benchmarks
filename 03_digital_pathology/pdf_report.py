"""Generate a compact external technical brief from measured pathology results."""
import json
from pathlib import Path
import fitz

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
A = json.loads((RESULTS / "classification_full/summary.json").read_text())
B = json.loads((RESULTS / "segmentation/summary.json").read_text())
OUT = RESULTS / "Cynaps_Digital_Pathology_Robustness_Benchmark.pdf"
DOC = fitz.open()
W, H = 595, 842
INK = (0.09, 0.15, 0.19)
TEAL = (0.02, 0.43, 0.45)
MUTED = (0.34, 0.41, 0.44)
LINE = (0.82, 0.87, 0.88)
PALE = (0.93, 0.97, 0.97)
LABELS = {"baseline": "Baseline", "hematoxylin_low": "Hematoxylin 0.75x",
          "hematoxylin_high": "Hematoxylin 1.25x", "eosin_low": "Eosin 0.75x",
          "eosin_high": "Eosin 1.25x", "blur": "Gaussian blur",
          "half_resolution": "Half-resolution", "jpeg50": "JPEG quality 50"}


def text(p, x, y, width, height, value, size=11, color=INK, font="helv"):
    box = fitz.Rect(x, y, x + width, y + height)
    remaining = p.insert_textbox(box, value, fontsize=size, fontname=font, color=color, lineheight=1.25)
    if remaining < 0:
        raise RuntimeError(f"Text does not fit: {value[:90]}")


def page(kicker, heading, subtitle):
    p = DOC.new_page(width=W, height=H)
    p.draw_rect(fitz.Rect(0, 0, W, 8), color=TEAL, fill=TEAL)
    text(p, 42, 30, 511, 20, "CYNAPS  /  INDEPENDENT MODEL EVALUATION", 10, TEAL, "hebo")
    text(p, 42, 61, 511, 22, kicker.upper(), 11, TEAL, "hebo")
    text(p, 42, 85, 511, 61, heading, 26, INK, "hebo")
    text(p, 42, 153, 511, 54, subtitle, 12, MUTED)
    p.draw_line(fitz.Point(42, 790), fitz.Point(553, 790), color=LINE)
    text(p, 42, 801, 400, 18, "Cynaps  |  Research benchmark  |  December 2026", 9, MUTED)
    text(p, 518, 801, 35, 18, f"{p.number + 1:02}", 9, MUTED, "hebo")
    return p


def heading(p,y,value):
    text(p,42,y,511,27,value,15,TEAL,"hebo")


def para(p,y,value,height=72):
    text(p,42,y,511,height,value,11)


def card(p,x,y,w,number,label,detail):
    p.draw_rect(fitz.Rect(x,y,x+w,y+107),color=LINE,fill=PALE,radius=.04)
    text(p,x+13,y+11,w-26,38,number,24,TEAL,"hebo")
    text(p,x+13,y+49,w-26,24,label,11,INK,"hebo")
    text(p,x+13,y+72,w-26,30,detail,9,MUTED)


def pct(x):
    return f"{100*x:.2f}%"


def pp(x):
    return f"{100*x:+.2f}"


def ci(x):
    return f"[{100*x[0]:+.2f}, {100*x[1]:+.2f}]"


def table(p, y, headers, rows, widths):
    x0 = 42
    row_h = 29
    for i,row in enumerate([headers,*rows]):
        top = y + row_h*i
        if i == 0:
            p.draw_rect(fitz.Rect(x0,top,553,top+row_h),color=PALE,fill=PALE)
        elif i % 2 == 0:
            p.draw_rect(fitz.Rect(x0,top,553,top+row_h),color=(.97,.98,.98),fill=(.97,.98,.98))
        x=x0
        for value,w in zip(row,widths):
            text(p,x+5,top+7,w-10,22,str(value),9,TEAL if i==0 else INK,"hebo" if i==0 else "helv")
            x+=w
        p.draw_line(fitz.Point(x0,top+row_h),fitz.Point(553,top+row_h),color=LINE,width=.4)


def figure(p, y, path, caption, maxheight):
    image = fitz.Pixmap(str(path))
    scale = min(511/image.width, maxheight/image.height)
    w,h = image.width*scale,image.height*scale
    p.insert_image(fitz.Rect(42,y,42+w,y+h),filename=str(path))
    text(p,42,y+h+5,511,43,caption,10,MUTED)


p=page("Technical report","Digital pathology robustness benchmark","An independent paired stress test of pretrained tissue classification and nuclei instance segmentation models.")
card(p,42,218,249,"7,180","Classification test images","Entire official PathMNIST test partition.")
card(p,304,218,249,"31","Segmentation images","One seeded NuInsSeg patch per organ group.")
card(p,42,338,249,"51.41 pp","Largest accuracy loss","Half-resolution resampling, versus baseline.")
card(p,304,338,249,"+5.08 pp","Segmentation PQ change","Gaussian blur, versus baseline.")
heading(p,475,"Executive findings")
para(p,502,"The ResNet-18 classifier reached 91.27% baseline accuracy, but fell to 39.86% after half-resolution resampling. The strongest stain-related accuracy loss was 12.12 percentage points under increased eosin.",61)
para(p,569,"StarDist reached 35.89% mean baseline panoptic quality and 58.85% foreground Dice. Increased hematoxylin reduced PQ to 34.05%; blur raised it to 40.97%. Results reveal different sensitivities across tasks.",69)
heading(p,650,"Why this matters for a pilot")
para(p,676,"A controlled evaluation on a team's existing model and reference labels can reveal which preprocessing changes materially affect performance, identify vulnerable tissue classes and provide paired failure examples for review.",76)

p=page("01 / Classification","Tissue classification results","Official PathMNIST external test partition; frozen MedMNIST ResNet-18 (28 px), replicate 1. Each condition uses the same 7,180 patches.")
rows=[]
for k,label in LABELS.items():
    m=A["metrics"][k]
    rows.append([label,pct(m["accuracy"]),pct(m["macro_f1"]),pp(m["accuracy_delta"]),ci(m["accuracy_delta_ci95"])])
table(p,218,["Condition","Accuracy","Macro F1","Delta (pp)","95% CI (pp)"],rows,[146,77,78,77,133])
heading(p,503,"Failure pattern")
para(p,530,"Half-resolution resampling changed 58.66% of predictions and introduced errors on 53.06% of all patches. Lymphocyte recall fell from 99.37% to 0%; smooth muscle recall fell from 82.60% to 0.51%.",62)
figure(p,607,RESULTS/"classification_full/half_resolution_1.png","Case 0: adenocarcinoma epithelium (baseline correct); half-resolution prediction changed to mucus.",122)

p=page("02 / Segmentation","Nuclei segmentation results","NuInsSeg, a fixed sample of 31 annotated 512 px H&E patches spanning human and mouse organs. Frozen StarDist 2D versatile H&E model.")
rows=[]
for k,label in LABELS.items():
    m=B["metrics"][k]
    rows.append([label,pct(m["dice"]),pct(m["instance_f1"]),pct(m["panoptic_quality"]),pp(m["panoptic_quality_delta"]),ci(m["panoptic_quality_delta_ci95"])])
table(p,218,["Condition","Dice","Inst. F1","PQ","Delta (pp)","95% CI (pp)"],rows,[124,60,66,62,75,124])
heading(p,503,"Failure pattern")
para(p,530,"Baseline mean absolute count error was 26.61 nuclei per patch. Increased hematoxylin reduced Dice by 3.19 percentage points. Blur improved mean PQ by 5.08 points (95% paired interval +2.50 to +7.62). Gains are model- and sample-specific.",68)
figure(p,612,RESULTS/"segmentation/hematoxylin_high_1.png","Mouse kidney case 35: original | stain shift | reference | baseline prediction | shifted prediction.",119)

p=page("03 / Methodology","Reproducible stress testing","Seven controlled perturbations, plus an unmodified baseline. No model retuning or label resampling was performed.")
heading(p,218,"Data and fixed models")
para(p,244,"PathMNIST: official 28 x 28 RGB colorectal histology test partition, nine tissue classes. NuInsSeg: 31 seeded organ groups, one 512 x 512 patch each, with modified instance labels and ambiguous-area masks. Classification weights are from MedMNIST; segmentation uses StarDist's published H&E weights.",83)
heading(p,337,"Perturbations and evaluation")
para(p,363,"H&E stain components were scaled at 0.75x and 1.25x; Gaussian blur used sigma 0.8 (28 px) or 2.0 (512 px). Half-resolution bilinear downsampling/upsampling and JPEG quality 50 were also tested. Identical model preprocessing was applied across conditions.",80)
heading(p,452,"Metrics and uncertainty")
para(p,478,"Classification: accuracy, macro F1, balanced accuracy, confusion matrix, class recall and prediction flip rate. Segmentation: foreground Dice and IoU, instance F1, panoptic quality (IoU > 0.5), and count error. Ambiguous pixels were excluded. Paired bootstrap intervals used 1,000 draws, seed 42; patch-level for classification and organ-group level for segmentation.",98)
heading(p,591,"Limitations")
para(p,617,"Synthetic shifts do not establish sensitivity to real scanner or laboratory variation. PathMNIST is low-resolution; patient identifiers are unavailable for clustered intervals. NuInsSeg is a small, organ-balanced sample, and training overlap has not been independently audited. Results are exploratory and do not establish clinical validity.",104)
text(p,42,744,511,28,"Reproducibility: exact model/data hashes, version information and per-case CSVs are available with the benchmark source.",9,MUTED)

p=page("04 / Pilot proposal","Apply the benchmark to your model","A focused, independent evaluation adapted to an existing digital pathology use case.")
heading(p,216,"Proposed inputs")
para(p,242,"A small, de-identified set of representative H&E patches, existing reference labels or instance masks, and an inference endpoint or frozen checkpoint. Include the team's standard preprocessing specification and any known challenging stain or scanner conditions.",80)
heading(p,332,"Proposed evaluation")
para(p,358,"Agree on baseline metrics and relevant perturbations, then run matched cases through the unchanged model. Compare class-level and instance-level metrics, confidence intervals, failure cases and applicable model versions. Review results with the team's engineers.",78)
heading(p,445,"Pilot deliverables")
para(p,471,"Paired metrics and raw case results, a ranked failure gallery, a reproducible configuration, and a brief of the largest observed sensitivities with actionable follow-up checks. The pilot's sample size and pass/fail criteria are agreed together before running.",86)
heading(p,568,"Public sources")
refs=[
("PathMNIST dataset", "https://doi.org/10.5281/zenodo.10519652"),
("MedMNIST pretrained weights", "https://doi.org/10.5281/zenodo.7782113"),
("NuInsSeg dataset", "https://doi.org/10.5281/zenodo.10518968"),
("NuInsSeg study", "https://doi.org/10.1038/s41597-024-03117-2"),
("StarDist pretrained model", "https://github.com/stardist/stardist"),
]
for i,(title,url) in enumerate(refs):
    y=595+i*24
    text(p,42,y,511,20,f"{title}: {url}",10,TEAL)
    p.insert_link({"kind":fitz.LINK_URI,"from":fitz.Rect(42,y,553,y+19),"uri":url})
text(p,42,727,511,42,"Repository: github.com/akashkhedar/cynaps-benchmarks",10,TEAL,"hebo")
p.insert_link({"kind":fitz.LINK_URI,"from":fitz.Rect(42,727,553,751),"uri":"https://github.com/akashkhedar/cynaps-benchmarks"})
DOC.set_metadata({"title":"Cynaps Digital Pathology Robustness Benchmark","author":"Cynaps","subject":"Paired classification and nuclei segmentation stress testing"})
DOC.save(OUT,garbage=4,deflate=True)
print(OUT)


