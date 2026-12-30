"""Recreate CXR audit plots from aggregate result files."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-dir",type=Path,default=root/"outputs")
    parser.add_argument("--out-dir",type=Path,default=root/"charts")
    args=parser.parse_args()
    args.out_dir.mkdir(parents=True,exist_ok=True)
    pop=json.loads((args.data_dir/"population_stats.json").read_text(encoding="utf-8"))["population_stats"]
    model=json.loads((args.data_dir/"benchmark_15k_analysis.json").read_text(encoding="utf-8"))
    plt.style.use("dark_background")
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(args.out_dir/name,dpi=180,facecolor=fig.get_facecolor())
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,8))
    rows=sorted(pop["per_class"],key=lambda x:x["fleiss_kappa"])
    ax.barh([x["label"] for x in rows],[x["fleiss_kappa"] for x in rows],color="#9d83ee")
    ax.set_xlim(0,1); ax.set_xlabel("Fleiss' kappa"); ax.set_title("VinDr-CXR: per-class inter-reader agreement (15,000 scans)")
    save(fig,"recreated_01_fleiss_kappa.png")
    fig,ax=plt.subplots(figsize=(12,6))
    classes=list(model["youden_calibration"]); y=np.arange(len(classes))
    a=[model["youden_calibration"][k]["default_sens"] for k in classes]
    b=[model["youden_calibration"][k]["youden_sens"] for k in classes]
    ax.barh(y-.2,a,.4,label="Default 0.55",color="#9d83ee")
    ax.barh(y+.2,b,.4,label="Youden optimum",color="#45c7a8")
    ax.set_yticks(y,classes); ax.set_xlim(0,1); ax.set_xlabel("Sensitivity"); ax.legend(); ax.set_title("Threshold sensitivity on the same evaluation set")
    save(fig,"recreated_02_threshold_calibration.png")
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(12,5))
    strata=model["binary_by_stratum"]
    fpr=[100*v["fp"]/(v["fp"]+v["tn"]) for v in strata.values()]
    ax.bar(range(len(strata)),fpr,color="#e8a65e")
    ax.set_xticks(range(len(strata)),[k.replace("_","\n") for k in strata]); ax.set_ylabel("False positive rate (%)"); ax.set_title("False positives by reader stratum")
    d=model["dicom_vs_png_50_parity"]
    names=["Probability r","Mean absolute error","Maximum absolute difference"]
    ax2.barh(names,[d["pearson_r"],d["mae"],d["max_abs_diff"]],color="#9d83ee")
    ax2.set_xlim(0,1); ax2.set_title("50 matched scans / 600 probability pairs")
    save(fig,"recreated_03_strata_windowing.png")

if __name__=="__main__":
    main()
