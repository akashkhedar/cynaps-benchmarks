"""Render the verified comparative study as a short shareable technical PDF."""
import argparse
import json
from pathlib import Path
import fitz

TEAL=(.02,.43,.45); INK=(.10,.16,.19); MUTED=(.34,.41,.44); LINE=(.81,.86,.87); PALE=(.93,.97,.97)
W,H=595,842
CONDITIONS=("baseline","hematoxylin_high","eosin_high","blur","half_resolution","jpeg50","double_field")
LABELS=("Baseline","Hematoxylin 1.25x","Eosin 1.25x","Gaussian blur","Half resolution","JPEG quality 50","Double field of view")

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
    text(p,42,802,470,18,"Cynaps  |  Whole-slide pathology V3  |  December 2026",9,MUTED)
    text(p,520,802,33,18,f"{p.number+1:02}",9,MUTED,"hebo")
    return p

def head(p,y,title):text(p,42,y,511,26,title,15,TEAL,"hebo")
def para(p,y,s,h=70):text(p,42,y,511,h,s,11)
def card(p,x,y,w,value,label):
    p.draw_rect(fitz.Rect(x,y,x+w,y+96),color=LINE,fill=PALE,radius=.04)
    text(p,x+13,y+10,w-26,38,value,24,TEAL,"hebo")
    text(p,x+13,y+48,w-26,44,label,11,INK,"hebo")

def table(p,y,headers,rows,widths,h=28):
    for i,row in enumerate([headers,*rows]):
        top=y+i*h
        if i==0:p.draw_rect(fitz.Rect(42,top,553,top+h),color=PALE,fill=PALE)
        elif i%2==0:p.draw_rect(fitz.Rect(42,top,553,top+h),color=(.97,.98,.98),fill=(.97,.98,.98))
        x=42
        for value,w in zip(row,widths):
            text(p,x+5,top+6,w-10,h-7,str(value),9,TEAL if i==0 else INK,"hebo" if i==0 else "helv");x+=w
        p.draw_line(fitz.Point(42,top+h),fitz.Point(553,top+h),color=LINE,width=.4)

def f(x):return "N/A" if x is None else f"{x:.3f}"
def pct(x):return f"{100*x:.1f}%"

def main():
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,default=Path("results"));a=p.parse_args();r=a.results
    m=json.loads((r/"mil_summary.json").read_text());e=json.loads((r/"encoder_summary.json").read_text())
    assert not m["pending"]
    doc=fitz.open()
    small=m["metrics"]["small"];medium=m["metrics"]["medium"]
    p=211
    page1=page(doc,"EXECUTIVE BRIEF","MIL and pathology representation stability","A paired comparison of freshly trained gated ABMIL and CLAM-SB heads, using two frozen HistoEncoder variants.")
    card(page1,42,p,249,"22","Whole-slide images")
    card(page1,304,p,249,"8 / 8 / 6","Train / held-out / external")
    card(page1,42,p+110,249,f(small["CLAM-SB"]["test"]["baseline"]["mean_auc"]),"Small encoder + CLAM-SB AUC")
    card(page1,304,p+110,249,f(small["ABMIL"]["test"]["baseline"]["mean_auc"]),"Small encoder + ABMIL AUC")
    head(page1,440,"Key finding: accuracy and sampling stability")
    para(page1,468,"CLAM-SB achieved higher mean held-out slide AUC with both encoders. ABMIL produced a smaller baseline max-to-min score range across repeated half-size bags with both encoders. The two measurements capture distinct properties of a model, and a higher AUC does not establish lower variability.",90)
    para(page1,570,"The cohort is small, AUC seed ranges overlap, and neither head is clinically validated. The study uses synthetic perturbations and sampled bags; it does not contain adjacent histological sections or replicate the original CLAM publication.",78)
    head(page1,665,"Experimental scope")
    para(page1,692,"Two pathology encoders, two MIL heads, three fixed training seeds, 1,408 native tissue regions, 13,568 frozen embedding vectors and 1,176 paired MIL score records. All test labels excluded from training.",65)
    p=page(doc,"01 / MIL COMPARISON","Discrimination versus sampling stability","CAMELYON16: eight independent training slides and eight official test slides. Fixed weak slide labels and common features.")
    rows=[]
    for encoder,heads in m["metrics"].items():
        for head_name,data in heads.items():
            b=data["test"]["baseline"];band=b["auc_seed_range"]
            rows.append([encoder,head_name,f(b["mean_auc"]),f"{f(band[0])}-{f(band[1])}",f(b["mean_balanced_accuracy"]),f(b["mean_bag_range"])])
    table(p,215,["Encoder","Head","Mean AUC","Seed range","Bal. acc.","Bag range"],rows,[83,90,75,107,78,78])
    head(p,378,"Matched training design")
    para(p,405,"Gated ABMIL and CLAM-SB-style heads share the same projection, attention pooling and slide classifier. CLAM adds class-specific top/bottom attention-ranked instance clustering loss. Three seeds (42, 43, 44), 35 fixed epochs, identical learning settings and no held-out tuning.",86)
    head(p,505,"How to read bag range")
    para(p,532,"Every held-out slide has 64 independently selected tissue regions. Thirty seeded half-bags contain 32 regions each. The bag range is maximum minus minimum score across these draws. It describes sampling sensitivity, not a statistical interval or actual serial-cut variation.",82)
    head(p,632,"Interpretation")
    para(p,659,"These results support investigating AUC together with model stability. The observed advantage in mean AUC and difference in bag range are exploratory, not evidence of a universally better architecture.",70)

    p=page(doc,"02 / FOUNDATION ENCODERS","Matched representation robustness","Frozen HistoEncoder small and medium, evaluated on 8 CAMELYON16 test slides and 6 TCGA-LUAD external slides.")
    rows=[]
    for c,label in zip(CONDITIONS,LABELS):
        vals=[e["models"][enc]["datasets"][data][c]["mean_cosine"] for enc,data in (("small","CAMELYON16"),("medium","CAMELYON16"),("small","TCGA-LUAD"),("medium","TCGA-LUAD"))]
        rows.append([label,*map(f,vals)])
    table(p,215,["Condition","CAM small","CAM medium","LUAD small","LUAD med."],rows,[151,90,90,90,90])
    head(p,462,"Same-region retrieval")
    para(p,488,"For each shifted tile, the experiment finds the nearest baseline embedding within that slide. Double field-of-view had the largest representation drift and the lowest same-region retrieval. This changes tissue coverage, so it is a different stress from color or compression.",83)
    head(p,585,"Checkpoint context")
    para(p,611,"HistoEncoder small (384 dimensions) and medium (512 dimensions) are variants of one prostate-histology self-supervised foundation-model family. Native regions and model-specified preprocessing are held constant across models. Representation similarity does not measure disease-specific classification accuracy.",92)

    p=page(doc,"03 / PAIRED OUTPUTS","MIL score sensitivity by condition","Mean absolute score change from each head's own baseline on CAMELYON16 held-out slide bags, averaged across three seeds.")
    rows=[]
    for c,label in zip(CONDITIONS,LABELS):
        vals=[m["metrics"][enc][head_name]["test"][c]["mean_abs_score_delta"] for enc,head_name in (("small","ABMIL"),("small","CLAM-SB"),("medium","ABMIL"),("medium","CLAM-SB"))]
        rows.append([label,*map(f,vals)])
    table(p,215,["Condition","Small ABMIL","Small CLAM","Med. ABMIL","Med. CLAM"],rows,[151,90,90,90,90])
    head(p,462,"External data probes")
    para(p,489,"TCGA-LUAD is an out-of-domain lung tissue source for a lymph-node metastasis task. The external predictions are used only to compare paired changes in model scores and attention ranks. Diagnostic accuracy is not reported for these slides.",80)
    head(p,582,"Meaningful next step")
    para(p,609,"A larger patient-separated validation cohort with reliable lesion labels, a committed model calibration strategy and authorized paired serial sections would test whether the same accuracy-stability relationship holds in a team's workflow.",78)

    p=page(doc,"04 / REPRODUCIBILITY","Protocol and limits","Independent public-data research, with complete cohort and derived feature provenance archived.")
    head(p,212,"Cohort and retrieval")
    para(p,238,"CAMELYON16: two train and two test slides per site/class stratum; positives selected as macro-metastatic for training. Six TCGA-LUAD diagnostic cases retained from V2. All slide IDs are disjoint between training and testing. Slide-size-based selection introduces bias.",73)
    para(p,322,"Ten V2 files were fully downloaded and matched official MD5. Twelve new slides were accessed through verified byte ranges with consistent S3 ETag and per-range SHA256. Full-file MD5 is not established for sparse reads. Derived feature bags, coordinates, exact selection and range logs are archived.",82)
    head(p,418,"Limitations")
    para(p,444,"Small test sample, sparse sampling, one foundation-model family and synthetic perturbations limit generalization. Seed variability is not a confidence interval. This study does not estimate clinical accuracy on lung tissue, evaluate paired biological cuts or establish an approval threshold.",79)
    head(p,535,"Sources")
    refs=[("CLAM","https://github.com/mahmoodlab/CLAM"),("ABMIL","https://github.com/AMLab-Amsterdam/AttentionDeepMIL"),("HistoEncoder","https://arxiv.org/abs/2411.11458"),("CAMELYON16","https://camelyon16.grand-challenge.org/Data/"),("TCGA-LUAD","https://portal.gdc.cancer.gov/projects/TCGA-LUAD")]
    for i,(name,url) in enumerate(refs):
        y=562+i*25;text(p,42,y,511,20,f"{name}: {url}",9,TEAL);p.insert_link({"kind":fitz.LINK_URI,"from":fitz.Rect(42,y,553,y+18),"uri":url})
    text(p,42,715,511,49,"Reproducible scripts, features and paired evidence: github.com/akashkhedar/cynaps-benchmarks",10,TEAL,"hebo")
    p.insert_link({"kind":fitz.LINK_URI,"from":fitz.Rect(42,715,553,760),"uri":"https://github.com/akashkhedar/cynaps-benchmarks"})
    out=r/"Cynaps_MIL_Foundation_Benchmark_V3.pdf";doc.set_metadata({"title":"Cynaps MIL and Foundation Benchmark V3","author":"Cynaps"});doc.save(out,garbage=4,deflate=True);print(out)

if __name__=="__main__":main()

