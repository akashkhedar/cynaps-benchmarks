from pathlib import Path
import json
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parent

def run(*args):
    subprocess.run([sys.executable, *map(str,args)],cwd=ROOT,check=True)

def main():
    with tempfile.TemporaryDirectory() as temp:
        target=Path(temp)
        speech=ROOT/"02_speechocean762"
        result=target/"speech.json"
        run(speech/"scripts/score_predictions.py","--predictions",speech/"outputs/slr101_whisper_eval.json","--out",result)
        expected=json.loads((speech/"outputs/slr101_benchmark_analysis.json").read_text(encoding="utf-8"))
        assert json.loads(result.read_text(encoding="utf-8"))==expected,"Archived speech metrics differ"
        run(speech/"scripts/generate_speech_charts.py","--out-dir",target/"speech_charts")
        run(ROOT/"01_vindr_cxr/scripts/generate_cxr_charts.py","--out-dir",target/"cxr_charts")
        assert len(list((target/"speech_charts").glob("*.png")))==3
        assert len(list((target/"cxr_charts").glob("*.png")))==3
        print("PASS: exact archived speech scoring and six regenerated charts")

if __name__=="__main__":
    main()
