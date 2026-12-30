"""Verify shared cohorts, cached feature hashes and published aggregate metrics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from evaluate_mil import summarize, CONDITIONS


def main():
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,default=Path("results"));a=p.parse_args()
    r=a.results
    m=json.loads((r/"mil_summary.json").read_text()); e=json.loads((r/"encoder_summary.json").read_text())
    splits=[{x["slide_id"] for x in m[k]} for k in ("train","test","external_unlabelled")]
    assert all(not (splits[i]&splits[j]) for i in range(3) for j in range(i+1,3))
    common=splits[0]|splits[1]|splits[2]
    for encoder in ("small","medium"):
        meta=json.loads((r/encoder/"metadata.json").read_text())
        assert not meta["pending"] and {x["slide_id"] for x in meta["completed"]}==common
        for x in meta["completed"]:
            f=r/encoder/f"{x['slide_id']}.npz"
            with f.open("rb") as stream:
                assert hashlib.file_digest(stream,"sha256").hexdigest()==x["feature_sha256"]
            with np.load(f,allow_pickle=False) as d:
                assert len(d["coordinates"])==x["configuration"]["count"]
                for condition in x["configuration"]["conditions"]:
                    assert np.isfinite(d[condition]).all()
                    assert d[condition].shape==(len(d["coordinates"]),meta["feature_dim"])
    for slide in common:
        with np.load(r/"small"/f"{slide}.npz") as a0,np.load(r/"medium"/f"{slide}.npz") as a1:
            assert np.array_equal(a0["coordinates"],a1["coordinates"])
    rows=[]
    with (r/"mil_predictions.csv").open(newline="",encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            row["seed"]=int(row["seed"])
            row["label"]=int(row["label"]) if row["label"] else None
            for key in ("score","baseline_score","abs_delta","bag_range","attention_jaccard","embedding_cosine"):
                row[key]=float(row[key])
            assert 0<=row["score"]<=1 and 0<=row["bag_range"]<=1
            assert abs(row["abs_delta"]-abs(row["score"]-row["baseline_score"]))<1e-10
            rows.append(row)
    assert len(rows)==2*2*len(m["seeds"])*(len(splits[1])+len(splits[2]))*len(CONDITIONS)
    assert len({(r["encoder"],r["head"],r["seed"],r["slide_id"],r["condition"]) for r in rows})==len(rows)
    assert set(e["common_slides"])==splits[1]|splits[2]
    assert summarize(rows)==m["metrics"]
    print(f"Verified: {len(splits[0])} train, {len(splits[1])} held-out, {len(splits[2])} external slides; {len(rows)} MIL score records; matching feature coordinates and SHA256.")
if __name__=="__main__":main()
