"""Download the public catalogs used by the deterministic pilot selector."""
import json
from pathlib import Path
import time
import requests
ROOT=Path("inputs")
ROOT.mkdir(exist_ok=True)
S3="https://camelyon-dataset.s3.amazonaws.com/"

def retrieve(url,params=None):
    for attempt in range(4):
        try:
            r=requests.get(url,params=params,timeout=90);r.raise_for_status();return r.content
        except requests.RequestException:
            if attempt==3: raise
            time.sleep(2**attempt)

for prefix in ("CAMELYON16/images/test_",):
    (ROOT/("s3_"+prefix.replace("/","_")+".xml")).write_bytes(retrieve(S3,{"list-type":"2","prefix":prefix,"max-keys":1000}))
(ROOT/"camelyon_reference.csv").write_bytes(retrieve(S3+"CAMELYON16/evaluation/reference.csv"))
(ROOT/"camelyon_checksums.md5").write_bytes(retrieve(S3+"CAMELYON16/checksums.md5"))
filters={"op":"and","content":[{"op":"in","content":{"field":"cases.project.project_id","value":["TCGA-LUAD"]}},{"op":"in","content":{"field":"files.data_type","value":["Slide Image"]}},{"op":"in","content":{"field":"files.experimental_strategy","value":["Diagnostic Slide"]}},{"op":"in","content":{"field":"files.access","value":["open"]}},{"op":"in","content":{"field":"files.data_format","value":["SVS"]}}]}
(ROOT/"gdc_luad.json").write_bytes(retrieve("https://api.gdc.cancer.gov/files",{"filters":json.dumps(filters),"fields":"file_id,file_name,file_size,md5sum,cases.submitter_id,cases.project.project_id","size":1000,"format":"JSON"}))
