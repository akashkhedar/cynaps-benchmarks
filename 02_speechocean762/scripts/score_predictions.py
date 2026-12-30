"""Recompute published fair scores from the derived prediction file."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from speech_model_eval import wer, cer, safe_corr
from generate_speech_charts import norm_fair, DIGITS

def score(data):
    rows = data["predictions"]
    a = {key: np.array([r[key] for r in rows]) for key in ("accuracy_mean","fluency_mean","prosodic_mean","accuracy_spread","age","conf_16k")}
    w = np.array([wer(r["ref"],r["hyp_16k"],norm_fair) for r in rows])
    c = np.array([cer(r["ref"],r["hyp_16k"],norm_fair) for r in rows])
    z = w == 0
    def pct(mask): return round(100*float(np.mean(mask)),2)
    def mean(v): return round(float(np.mean(v)),4)
    o = {"mean_wer_16k":mean(w),"mean_cer_16k":mean(c),"n_zero_wer":int(z.sum()),"pct_zero_wer":pct(z)}
    dimensions = {"accuracy":a["accuracy_mean"]<7,"fluency":a["fluency_mean"]<7,"prosody":a["prosodic_mean"]<7}
    dimensions["any_dim"] = np.logical_or.reduce(list(dimensions.values()))
    for label, mask in dimensions.items():
        count=int((mask & z).sum())
        o[f"zero_wer_yet_{label}_lt7"]=count
        o[f"zero_wer_yet_{label}_lt7_pct"]=round(100*count/max(int(z.sum()),1),2)
    correlations={}
    for key in ("accuracy","fluency","prosodic"):
        correlations[f"neg_wer_vs_{key}"]=safe_corr(-w,a[f"{key}_mean"])
        correlations[f"conf_vs_{key}"]=safe_corr(a["conf_16k"],a[f"{key}_mean"])
    strata={}
    for label,mask in (("low_spread_le1",a["accuracy_spread"]<=1),("mid_spread_2",a["accuracy_spread"]==2),("high_spread_ge3",a["accuracy_spread"]>=3),("adult_ge18",a["age"]>=18),("child_lt18",a["age"]<18)):
        if mask.any():
            strata[label]={"n":int(mask.sum()),"mean_wer":mean(w[mask]),"mean_cer":mean(c[mask]),"pct_zero_wer":pct(z[mask]),"mean_accuracy":round(float(a["accuracy_mean"][mask].mean()),3),"corr_neg_wer_vs_acc":safe_corr(-w[mask],a["accuracy_mean"][mask])}
    paired=[r for r in rows if "hyp_8k" in r]
    t={}
    if paired:
        w16=np.array([wer(r["ref"],r["hyp_16k"],norm_fair) for r in paired])
        w8=np.array([wer(r["ref"],r["hyp_8k"],norm_fair) for r in paired])
        c16=np.array([cer(r["ref"],r["hyp_16k"],norm_fair) for r in paired])
        c8=np.array([cer(r["ref"],r["hyp_8k"],norm_fair) for r in paired])
        drift=np.array([cer(r["hyp_16k"],r["hyp_8k"],norm_fair) for r in paired])
        changed=np.array([norm_fair(r["hyp_16k"])!=norm_fair(r["hyp_8k"]) for r in paired])
        # Exclude digit words in the reference and numerals in any transcript.
        nondigit=np.array([not any(x in DIGITS.values() for x in norm_fair(r["ref"]).split()) and not any(re.search(r"\d", r[k]) for k in ("ref", "hyp_16k", "hyp_8k")) for r in paired])
        exact=w16==0; broke=exact & (w8>0)
        t={"n_clips":len(paired),"wer_16k_mean":mean(w16),"wer_8k_mulaw_mean":mean(w8),"wer_abs_delta":round(float(w8.mean()-w16.mean()),4),"wer_rel_increase_pct":round(100*float((w8.mean()-w16.mean())/max(w16.mean(),1e-9)),2),"cer_16k_mean":mean(c16),"cer_8k_mulaw_mean":mean(c8),"pct_transcript_changed":pct(changed),"n_transcript_changed":int(changed.sum()),"mean_cer_16k_vs_8k":mean(drift),"wer_pearson_r_16k_vs_8k":safe_corr(w16,w8),"zero_wer_at_16k_count":int(exact.sum()),"zero_wer_at_16k_broke_at_8k_count":int(broke.sum()),"zero_wer_at_16k_broke_at_8k_pct":round(100*int(broke.sum())/max(int(exact.sum()),1),2),"catastrophic_flip_lt05_to_ge10":int(((w16<.5)&(w8>=1)).sum()),"nondigit_subset_n":int(nondigit.sum()),"nondigit_pct_changed":pct(changed[nondigit]),"nondigit_wer_16k":mean(w16[nondigit]),"nondigit_wer_8k":mean(w8[nondigit]),"nondigit_mean_drift_cer":mean(drift[nondigit])}
    return {"dataset":"speechocean762 (OpenSLR SLR101 + scores-detail.json)","model":data["model"],"normalization":"lowercase + strip punctuation + digit-by-digit word expansion (0-9 -> zero..nine)","n_clips":len(rows),"overall_fair":o,"correlations_vs_5expert_mean":correlations,"strata_fair":strata,"telephony_drift_8k_mulaw_fair":t}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=score(json.loads(args.predictions.read_text(encoding="utf-8")))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()

