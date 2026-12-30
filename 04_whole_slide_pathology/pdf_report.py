"""Shareable five-page WSI robustness brief from verified measurements."""
import argparse
import json
from pathlib import Path
import fitz

INK=(.10,.16,.19); TEAL=(.02,.43,.45); MUTED=(.34,.41,.44); LINE=(.81,.86,.87); PALE=(.93,.97,.97)
W,H=595,842

def text(p,x,y,w,h,s,size=11,color=INK,font="helv"):
    if p.insert_textbox(fitz.Rect(x,y,x+w,y+h),s,fontsize=size,fontname=font,color=color,lineheight=1.22)<0:
        raise ValueError(f"Text overflow: {s[:60]}")

def page(doc,kicker,title,subtitle):
    p=doc.new_page(width=W,height=H)
    p.draw_rect(fitz.Rect(0,0,W,8),color=TEAL,fill=TEAL)
    text(p,42,30,511,22,"CYNAPS  /  INDEPENDENT MODEL EVALUATION",10,TEAL,"hebo")
    text(p,42,61,511,22,kicker,11,TEAL,"hebo")
    text(p,42,88,511,54,title,25,INK,"hebo")
    text(p,42,152,511,53,subtitle,12,MUTED)
    p.draw_line(fitz.Point(42,790),fitz.Point(553,790),color=LINE)
    text(p,42,802,470,18,"Cynaps  |  Whole-slide research benchmark V2  |  December 2026",9,MUTED)
    text(p,520,802,33,18,f"{p.number+1:02}",9,MUTED,"hebo")
    return p

def head(p,y,title):text(p,42,y,511,26,title,15,TEAL,"hebo")
def para(p,y,s,h=70):text(p,42,y,511,h,s,11)
def card(p,x,y,w,value,label):
    p.draw_rect(fitz.Rect(x,y,x+w,y+96),color=LINE,fill=PALE,radius=.04)
    text(p,x+13,y+10,w-26,38,value,24,TEAL,"hebo")
    text(p,x+13,y+48,w-26,44,label,11,INK,"hebo")

def table(p,y,headers,rows,widths):
    for i,row in enumerate([headers,*rows]):
        top=y+i*28
        if i==0:p.draw_rect(fitz.Rect(42,top,553,top+28),color=PALE,fill=PALE)
        elif i%2==0:p.draw_rect(fitz.Rect(42,top,553,top+28),color=(.97,.98,.98),fill=(.97,.98,.98))
        x=42
        for value,w in zip(row,widths):
            text(p,x+5,top+6,w-10,23,str(value),9,TEAL if i==0 else INK,"hebo" if i==0 else "helv");x+=w
        p.draw_line(fitz.Point(42,top+28),fitz.Point(553,top+28),color=LINE,width=.4)

def f(x):return "N/A" if x is None else f"{x:.3f}"
def pct(x):return f"{100*x:.1f}%"
LABELS={"baseline":"Baseline","hematoxylin_low":"Hematoxylin 0.75x","hematoxylin_high":"Hematoxylin 1.25x","eosin_low":"Eosin 0.75x","eosin_high":"Eosin 1.25x","blur":"Gaussian blur","half_resolution":"Half resolution","jpeg50":"JPEG quality 50","double_field":"Double field of view"}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--results",type=Path,default=Path("results/full"));args=parser.parse_args()
    r=args.results
    d=json.loads((r/"summary.json").read_text());n=json.loads((r/"nuclei_summary.json").read_text())
    assert not d["pending"]
    cam=d["datasets"]["CAMELYON16"];lung=d["datasets"]["TCGA-LUAD"];b=cam["baseline"]
    doc=fitz.open()
    p=page(doc,"EXECUTIVE BRIEF","Whole-slide pathology robustness V2","Paired evaluation of pretrained metastasis scores and nuclei mask stability on CAMELYON16 and TCGA-LUAD.")
    card(p,42,215,249,str(len(d["slides"])),"Native whole-slide images")
    card(p,304,215,249,str(sum(s["tiles"] for s in d["slides"])),"Matched native regions")
    card(p,42,325,249,f(b["tile_auc"]),"Annotated local tumor tile AUC")
    card(p,304,325,249,f(b["sampled_slide_auc"]),"Independently sampled slide AUC")
    head(p,448,"Key findings")
    para(p,475,"The frozen MONAI detector performed strongly on the annotated local tumor tile subset. However, independently sampled slide scores had lower discrimination: the 64-region maximum missed high scores in both positive slides at an illustrative 0.5 threshold. The pilot demonstrates the sensitivity of sparse slide sampling. Neither threshold nor slide AUC is clinically calibrated.",96)
    para(p,582,f"Under JPEG quality 50, {pct(lung['jpeg50']['fraction_delta_gt_0_20'])} of TCGA-LUAD uniform regions moved by more than 0.20 in detector score, compared with {pct(cam['jpeg50']['fraction_delta_gt_0_20'])} of CAMELYON16 regions. TCGA-LUAD is out-of-domain for the lymph-node detector; these are stability observations.",79)
    head(p,674,"Scope")
    para(p,700,"4 site/class-balanced CAMELYON16 slides; 6 distinct TCGA-LUAD cases. 6,048 detector evaluations and 320 nuclei mask comparisons. Exploratory pilot; not clinical validation.",65)

    p=page(doc,"01 / DETECTOR STABILITY","Paired score variability","Frozen MONAI ResNet18; only independently sampled tissue regions enter the stability and bag metrics.")
    rows=[[LABELS[k],f(cam[k]["mean_abs_score_delta"]),pct(cam[k]["fraction_delta_gt_0_20"]),f(lung[k]["mean_abs_score_delta"]),pct(lung[k]["fraction_delta_gt_0_20"])] for k in LABELS]
    table(p,214,["Condition","CAM mean","CAM >0.20","LUAD mean","LUAD >0.20"],rows,[157,86,86,86,96])
    head(p,511,"Bag sampling instability")
    para(p,536,f"Using 30 fixed half-size bags per slide, baseline mean max-score range was {f(cam['baseline']['mean_bag_max_range'])} (CAMELYON16) and {f(lung['baseline']['mean_bag_max_range'])} (TCGA-LUAD). Bag pooling is a fixed max-score baseline, not a trained attention MIL model.",71)
    head(p,621,"Annotation-based local metrics")
    para(p,648,f"CAMELYON16: {b['labelled_tiles']} eligible sampled regions, {b['positive_tiles']} lesion-positive tiles. Baseline accuracy {pct(b['tile_accuracy'])}, local AUC {f(b['tile_auc'])}, coarse tumor-tile Dice {f(b['coarse_tumor_tile_dice'])}. Lesion-enriched regions are excluded from slide pooling.",79)
    text(p,42,744,511,32,"Score change is absolute, on the 0-1 sigmoid-score scale. These scores are not calibrated clinical probabilities.",10,MUTED)

    p=page(doc,"02 / NUCLEI STABILITY","Segmentation consistency","Frozen StarDist H&E model, four native tissue regions per slide. Reference for this consistency analysis is the model's own baseline mask.")
    rows=[[LABELS[k],f(n["datasets"]["CAMELYON16"][k]["mean_consistency_dice"]),f(n["datasets"]["CAMELYON16"][k]["mean_instance_consistency_f1"]),f(n["datasets"]["TCGA-LUAD"][k]["mean_consistency_dice"]),f(n["datasets"]["TCGA-LUAD"][k]["mean_instance_consistency_f1"])] for k in list(LABELS)[:-1]]
    table(p,214,["Condition","CAM Dice","CAM inst. F1","LUAD Dice","LUAD inst. F1"],rows,[157,86,86,86,96])
    head(p,485,"Interpretation")
    para(p,511,"Nuclei agreement against the baseline mask is a reproducible sensitivity measurement. It does not establish accuracy: an incorrect baseline mask can agree with an incorrect shifted mask. No independent nuclei reference masks were used on these whole slides.",76)
    head(p,606,"Why this matters")
    para(p,632,"Detection scores on lung tissue were particularly sensitive to preprocessing shifts even where nuclei masks remained relatively stable. The two tasks require distinct validation targets, suited to the customer's model and clinical workflow.",72)
    text(p,42,729,511,40,"40 patches, 8 conditions, 320 mask comparisons. Instance match criterion: IoU > 0.5.",10,MUTED)

    p=page(doc,"03 / FAILURE EVIDENCE","Paired failure examples","Illustrative largest detector-score shifts from the measured regions. These examples show instability, not necessarily diagnostic error.")
    examples=sorted(d["failure_examples"],key=lambda x:-x["delta"])[:2]
    for index,e in enumerate(examples):
        y=210+index*237
        text(p,42,y,511,26,f"{e['slide_id']}  |  {LABELS[e['condition']]}  |  absolute score delta {e['delta']:.3f}",12,TEAL,"hebo")
        p.insert_image(fitz.Rect(42,y+29,410,y+234),filename=str(r/e["file"]),keep_proportion=True)
    text(p,42,725,511,45,"The complete per-region score evidence, model hashes and selected slide manifest are provided in the reproducible benchmark archive.",10,MUTED)

    p=page(doc,"04 / METHODS & LIMITS","Reproducibility and pilot path","The protocol addresses synthetic shifts and repeated sampling in whole-slide images, motivated by adjacent-section robustness research.")
    head(p,210,"Data and paired conditions")
    para(p,236,"CAMELYON16 official test slides: 1 normal and 1 tumor slide per center, chosen by smallest file size. TCGA-LUAD: six unique cases with small diagnostic SVS files. 64 native 224 x 224 regions per slide, plus up to 16 lesion-enriched regions on each tumor slide. Original model intensity scaling is fixed.",81)
    para(p,322,"H/E component scaling at 0.75x and 1.25x, blur sigma 1.25, bilinear 224-to-112-to-224, JPEG quality 50, and a centered 448-to-224 field-of-view change. These are controlled stress conditions, not observed scanner variation or actual serial tissue sections.",82)
    head(p,414,"Pilot limitations")
    para(p,440,"The dataset selection is size-biased and small. Case-level findings are descriptive. TCGA-LUAD has no matched reference target for the lymph-node detector, and nuclei results use baseline masks, not ground truth. A pathology foundation-model comparison and trained CLAM/ABMIL aggregation are follow-on research.",91)
    head(p,535,"Proposed next evaluation")
    para(p,561,"Use a larger case-balanced cohort, clinically relevant magnification metadata, a fixed trained aggregator, paired same-block cuts where authorized, and independently annotated reference labels. Agree success criteria before testing a customer model.",70)
    head(p,643,"Sources")
    links=[("CAMELYON16","https://camelyon16.grand-challenge.org/Data/"),("TCGA-LUAD","https://portal.gdc.cancer.gov/projects/TCGA-LUAD"),("MONAI model","https://huggingface.co/MONAI/pathology_tumor_detection"),("StarDist","https://github.com/stardist/stardist")]
    for i,(title,url) in enumerate(links):
        y=671+i*23;text(p,42,y,511,20,f"{title}: {url}",9,TEAL);p.insert_link({"kind":fitz.LINK_URI,"from":fitz.Rect(42,y,553,y+18),"uri":url})
    out=r/"Cynaps_Whole_Slide_Pathology_V2.pdf"
    doc.set_metadata({"title":"Cynaps Whole-Slide Pathology Benchmark V2","author":"Cynaps"})
    doc.save(out,garbage=4,deflate=True);print(out)

if __name__=="__main__":main()

