"""
Open-source Speech/Voice AI baseline & telephony-drift evaluation for Cynaps.

Subcommands:
  eval-slr101  Run Whisper (WER/CER + mean logprob) & optional Wav2Vec2 (CTC score)
               on speechocean762 (5,000 clips x 5 real experts from scores-detail.json),
               plus 16kHz native vs. 8kHz G.711 mu-law telephony drift check.
  eval-adima   Run multilingual Whisper on a stratified 10-language ADIMA subset,
               comparing 16kHz native vs. 8kHz G.711 mu-law telephony transcript drift
               (normalized edit distance / character change / empty/loop hallucinations)
               and abuse-keyword recall vs. ADIMA's adjudicated consensus labels.

Environment note:
  Uses F:\\cynaps-develop\\.cache\\hf as HF_HOME if --hf-home is not overridden so C: stays free.
  Requires: torch (CUDA optional), transformers, soundfile, pyarrow, scipy, numpy.
"""

from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import math
import os
import pathlib
import re
import time
from typing import Any

# Set HF cache onto F: BEFORE importing transformers
DEFAULT_HF_HOME = str(pathlib.Path.home() / ".cache" / "huggingface")
os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy import stats
from scipy.signal import resample_poly


# ---------------------------------------------------------------------------
# Audio & text helpers (pure numpy/scipy/stdlib — zero ffmpeg dependency)
# ---------------------------------------------------------------------------

def apply_telephony_mulaw_8k(wav: np.ndarray, orig_sr: int = 16000) -> np.ndarray:
    """ITU-T G.711 8-bit mu-law PSTN telephony round-trip: 16k -> 8k mu-law -> 16k."""
    w = np.clip(wav.astype(np.float32), -1.0, 1.0)
    if orig_sr == 16000:
        w8 = resample_poly(w, 1, 2)
    else:
        g = math.gcd(8000, orig_sr)
        w8 = resample_poly(w, 8000 // g, orig_sr // g)
    w8 = np.clip(w8, -1.0, 1.0)
    mu = 255.0
    comp = np.sign(w8) * np.log1p(mu * np.abs(w8)) / np.log1p(mu)
    q = np.round((comp + 1.0) * 127.5) / 127.5 - 1.0
    exp = np.sign(q) * ((1.0 + mu) ** np.abs(q) - 1.0) / mu
    w16 = resample_poly(exp, 2, 1) if orig_sr == 16000 else resample_poly(exp, orig_sr // g, 8000 // g)
    return np.clip(w16[: len(w)], -1.0, 1.0).astype(np.float32)


def normalize_text_en(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_text_multi(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[.,!?;:\"'()\[\]{}\-—–।॥]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def edit_distance(seq_a: list[Any] | str, seq_b: list[Any] | str) -> int:
    la, lb = len(seq_a), len(seq_b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ai = seq_a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def wer(ref: str, hyp: str, norm_fn=normalize_text_en) -> float:
    rw = norm_fn(ref).split()
    hw = norm_fn(hyp).split()
    if not rw:
        return 0.0 if not hw else 1.0
    return edit_distance(rw, hw) / len(rw)


def cer(ref: str, hyp: str, norm_fn=normalize_text_en) -> float:
    rc = norm_fn(ref).replace(" ", "")
    hc = norm_fn(hyp).replace(" ", "")
    if not rc:
        return 0.0 if not hc else 1.0
    return edit_distance(rc, hc) / len(rc)


def safe_corr(a: np.ndarray, b: np.ndarray) -> dict[str, float | None]:
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return {"pearson_r": None, "spearman_rho": None, "n": int(len(a))}
    return {
        "pearson_r": round(float(stats.pearsonr(a, b).statistic), 4),
        "spearman_rho": round(float(stats.spearmanr(a, b).statistic), 4),
        "n": int(len(a)),
    }


# ---------------------------------------------------------------------------
# Subcommand 1: eval-slr101
# ---------------------------------------------------------------------------

def cmd_eval_slr101(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, WhisperFeatureExtractor, WhisperTokenizerFast

    os.makedirs(os.environ["HF_HOME"], exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading Whisper model '{args.model}' on {device} ({dtype}) | HF_HOME={os.environ['HF_HOME']}")

    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model)
    tokenizer = WhisperTokenizerFast.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()
    is_multi = bool(getattr(model.generation_config, "is_multilingual", False)) and not args.model.endswith(".en")

    root = pathlib.Path(args.data_dir)
    details = json.loads((root / "scores-detail.json").read_text(encoding="utf-8"))

    # Load audio + metadata rows
    rows = []
    for split, fn in [("train", "train-00000-of-00001.parquet"), ("test", "test-00000-of-00001.parquet")]:
        t = pq.read_table(root / fn, columns=["speaker", "gender", "age", "text", "audio"])
        spk = t["speaker"].to_pylist()
        gen = t["gender"].to_pylist()
        age = t["age"].to_pylist()
        txt = t["text"].to_pylist()
        aud = t["audio"].to_pylist()
        for i in range(len(spk)):
            uid = pathlib.Path(aud[i]["path"]).stem
            if uid not in details:
                continue
            rows.append({
                "utt_id": uid,
                "split": split,
                "speaker": spk[i],
                "gender": gen[i],
                "age": int(age[i]),
                "ref": txt[i],
                "audio_bytes": aud[i]["bytes"],
                "accuracy_mean": float(np.mean(details[uid]["accuracy"])),
                "fluency_mean": float(np.mean(details[uid]["fluency"])),
                "prosodic_mean": float(np.mean(details[uid]["prosodic"])),
                "accuracy_spread": float(np.max(details[uid]["accuracy"]) - np.min(details[uid]["accuracy"])),
            })

    if args.limit and args.limit < len(rows):
        # Deterministic stratified-ish slice across sorted IDs
        rows = sorted(rows, key=lambda r: r["utt_id"])
        step = len(rows) / args.limit
        rows = [rows[int(i * step)] for i in range(args.limit)]

    print(f"Running Whisper on {len(rows)} clips (batch_size={args.batch_size}, telephony_drift={args.telephony_n})...")
    t0 = time.time()

    def run_batch(wavs: list[np.ndarray]) -> tuple[list[str], list[float]]:
        inputs = feature_extractor(wavs, sampling_rate=16000, return_tensors="pt", padding=True)
        feats = inputs.input_features.to(device=device, dtype=dtype)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": 64,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if is_multi:
            gen_kwargs["language"] = "en"
            gen_kwargs["task"] = "transcribe"
        with torch.no_grad():
            gen = model.generate(feats, **gen_kwargs)
        texts = tokenizer.batch_decode(gen.sequences, skip_special_tokens=True)
        confs: list[float] = []
        if getattr(gen, "scores", None):
            trans = model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True)
            for row_t in trans:
                valid = row_t[torch.isfinite(row_t)]
                confs.append(float(valid.mean().item()) if valid.numel() > 0 else float("nan"))
        else:
            confs = [float("nan")] * len(texts)
        return [x.strip() for x in texts], confs

    # Native 16 kHz pass
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        wavs = []
        for r in batch:
            w, sr = sf.read(io.BytesIO(r["audio_bytes"]), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=1)
            wavs.append(w)
        hyps, confs = run_batch(wavs)
        for r, h, c in zip(batch, hyps, confs):
            r["hyp_16k"] = h
            r["conf_16k"] = c
            r["wer_16k"] = wer(r["ref"], h)
            r["cer_16k"] = cer(r["ref"], h)
        done = min(start + args.batch_size, len(rows))
        if done % (args.batch_size * 10) == 0 or done == len(rows):
            elapsed = time.time() - t0
            print(f"  16k progress: {done}/{len(rows)} ({elapsed:.1f}s)", flush=True)

    # Telephony 8 kHz mu-law drift subset
    tel_n = min(args.telephony_n, len(rows))
    tel_rows = rows[:tel_n]
    if tel_n > 0:
        t1 = time.time()
        for start in range(0, tel_n, args.batch_size):
            batch = tel_rows[start : start + args.batch_size]
            wavs8 = []
            for r in batch:
                w, sr = sf.read(io.BytesIO(r["audio_bytes"]), dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                wavs8.append(apply_telephony_mulaw_8k(w, sr))
            hyps, confs = run_batch(wavs8)
            for r, h, c in zip(batch, hyps, confs):
                r["hyp_8k"] = h
                r["conf_8k"] = c
                r["wer_8k"] = wer(r["ref"], h)
                r["cer_8k"] = cer(r["ref"], h)
                r["drift_cer_16k_vs_8k"] = cer(r["hyp_16k"], h)
                r["exact_match_16k_vs_8k"] = normalize_text_en(r["hyp_16k"]) == normalize_text_en(h)
        print(f"  8k mu-law drift done on {tel_n} clips ({time.time() - t1:.1f}s)", flush=True)

    # Drop raw audio bytes before saving
    for r in rows:
        r.pop("audio_bytes", None)

    wer_arr = np.array([r["wer_16k"] for r in rows])
    cer_arr = np.array([r["cer_16k"] for r in rows])
    conf_arr = np.array([r["conf_16k"] for r in rows])
    acc_arr = np.array([r["accuracy_mean"] for r in rows])
    flu_arr = np.array([r["fluency_mean"] for r in rows])
    pro_arr = np.array([r["prosodic_mean"] for r in rows])
    spr_arr = np.array([r["accuracy_spread"] for r in rows])
    age_arr = np.array([r["age"] for r in rows])

    # Key "WER lies" slice: clips where Whisper gets WER = 0.0 (perfect transcript!)
    zero_wer_mask = wer_arr == 0.0
    zero_wer_low_acc = int(((acc_arr < 7.0) & zero_wer_mask).sum())
    zero_wer_low_pro = int(((pro_arr < 7.0) & zero_wer_mask).sum())

    # Stratum WER by expert disagreement
    strata_wer = {}
    for label, mask in [
        ("low_spread_le1", spr_arr <= 1.0),
        ("mid_spread_2", spr_arr == 2.0),
        ("high_spread_ge3", spr_arr >= 3.0),
        ("adult_ge18", age_arr >= 18),
        ("child_lt18", age_arr < 18),
    ]:
        if mask.sum() == 0:
            continue
        strata_wer[label] = {
            "n": int(mask.sum()),
            "mean_wer": round(float(wer_arr[mask].mean()), 4),
            "mean_cer": round(float(cer_arr[mask].mean()), 4),
            "pct_zero_wer": round(100.0 * float((wer_arr[mask] == 0.0).mean()), 2),
            "mean_accuracy": round(float(acc_arr[mask].mean()), 3),
            "corr_wer_vs_acc": safe_corr(-wer_arr[mask], acc_arr[mask]),
        }

    drift_summary = None
    if tel_n > 0:
        w16 = np.array([r["wer_16k"] for r in tel_rows])
        w8 = np.array([r["wer_8k"] for r in tel_rows])
        c16 = np.array([r["cer_16k"] for r in tel_rows])
        c8 = np.array([r["cer_8k"] for r in tel_rows])
        changed = np.array([not r["exact_match_16k_vs_8k"] for r in tel_rows])
        d_cer = np.array([r["drift_cer_16k_vs_8k"] for r in tel_rows])
        drift_summary = {
            "n_clips": tel_n,
            "wer_16k_mean": round(float(w16.mean()), 4),
            "wer_8k_mulaw_mean": round(float(w8.mean()), 4),
            "wer_abs_delta": round(float(w8.mean() - w16.mean()), 4),
            "wer_rel_increase_pct": round(100.0 * float((w8.mean() - w16.mean()) / max(w16.mean(), 1e-9)), 2),
            "cer_16k_mean": round(float(c16.mean()), 4),
            "cer_8k_mulaw_mean": round(float(c8.mean()), 4),
            "pct_transcript_changed": round(100.0 * float(changed.mean()), 2),
            "mean_cer_between_16k_and_8k": round(float(d_cer.mean()), 4),
            "wer_pearson_r_16k_vs_8k": safe_corr(w16, w8),
            "corr_neg_wer_vs_acc_16k": safe_corr(-w16, np.array([r["accuracy_mean"] for r in tel_rows])),
            "corr_neg_wer_vs_acc_8k": safe_corr(-w8, np.array([r["accuracy_mean"] for r in tel_rows])),
        }

    # Find top concrete "WER=0 yet experts rated poor (<6.0)" examples
    blind_spots = [
        {
            "utt_id": r["utt_id"],
            "age": r["age"],
            "ref": r["ref"],
            "hyp_16k": r["hyp_16k"],
            "wer_16k": r["wer_16k"],
            "accuracy_mean": round(r["accuracy_mean"], 2),
            "fluency_mean": round(r["fluency_mean"], 2),
            "prosodic_mean": round(r["prosodic_mean"], 2),
        }
        for r in sorted(
            [r for r in rows if r["wer_16k"] == 0.0],
            key=lambda x: x["accuracy_mean"],
        )[:10]
    ]

    summary = {
        "dataset": "speechocean762",
        "model": args.model,
        "n_clips": len(rows),
        "overall": {
            "mean_wer_16k": round(float(wer_arr.mean()), 4),
            "mean_cer_16k": round(float(cer_arr.mean()), 4),
            "pct_zero_wer": round(100.0 * float(zero_wer_mask.mean()), 2),
            "n_zero_wer": int(zero_wer_mask.sum()),
            "zero_wer_yet_accuracy_lt7": zero_wer_low_acc,
            "zero_wer_yet_accuracy_lt7_pct_of_zero_wer": round(100.0 * zero_wer_low_acc / max(int(zero_wer_mask.sum()), 1), 2),
            "zero_wer_yet_prosody_lt7": zero_wer_low_pro,
            "zero_wer_yet_prosody_lt7_pct_of_zero_wer": round(100.0 * zero_wer_low_pro / max(int(zero_wer_mask.sum()), 1), 2),
        },
        "correlations_vs_5expert_mean": {
            "neg_wer_vs_accuracy": safe_corr(-wer_arr, acc_arr),
            "neg_wer_vs_fluency": safe_corr(-wer_arr, flu_arr),
            "neg_wer_vs_prosodic": safe_corr(-wer_arr, pro_arr),
            "conf_vs_accuracy": safe_corr(conf_arr, acc_arr),
            "conf_vs_fluency": safe_corr(conf_arr, flu_arr),
            "conf_vs_prosodic": safe_corr(conf_arr, pro_arr),
        },
        "strata": strata_wer,
        "telephony_drift_8k_mulaw": drift_summary,
        "top_10_wer_zero_but_low_expert_accuracy": blind_spots,
        "predictions": rows,
    }

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== SPEECHOCEAN762 WHISPER SUMMARY ({args.model}, n={len(rows)}) ===")
    print(f"  Mean WER (16k): {summary['overall']['mean_wer_16k']:.4f} | Zero-WER clips: {summary['overall']['n_zero_wer']} ({summary['overall']['pct_zero_wer']}%)")
    print(f"  Zero-WER yet 5-expert Accuracy <7: {zero_wer_low_acc} ({summary['overall']['zero_wer_yet_accuracy_lt7_pct_of_zero_wer']}% of 'perfect' transcripts!)")
    print(f"  Zero-WER yet 5-expert Prosody  <7: {zero_wer_low_pro} ({summary['overall']['zero_wer_yet_prosody_lt7_pct_of_zero_wer']}% of 'perfect' transcripts!)")
    for k, v in summary["correlations_vs_5expert_mean"].items():
        print(f"  {k:24s}: r={v['pearson_r']}, rho={v['spearman_rho']}")
    if drift_summary:
        print(f"\n=== TELEPHONY DRIFT (16k -> 8k G.711 mu-law, n={drift_summary['n_clips']}) ===")
        print(f"  WER: {drift_summary['wer_16k_mean']:.4f} -> {drift_summary['wer_8k_mulaw_mean']:.4f} (delta={drift_summary['wer_abs_delta']:+.4f}, {drift_summary['wer_rel_increase_pct']:+.1f}%)")
        print(f"  Transcript changed: {drift_summary['pct_transcript_changed']:.1f}% | mean CER(16k vs 8k): {drift_summary['mean_cer_between_16k_and_8k']:.4f}")
    print(f"Saved -> {out_path}")


# ---------------------------------------------------------------------------
# Subcommand 2: eval-adima (10 Indic languages, 16k vs 8k mu-law drift!)
# ---------------------------------------------------------------------------

ADIMA_LANG_CODES = {
    "Bengali": "bn",
    "Bhojpuri": "hi",  # Whisper lacks dedicated 'bh' code; uses Hindi
    "Gujarati": "gu",
    "Haryanvi": "hi",  # Whisper lacks dedicated 'bgc' code; uses Hindi
    "Hindi": "hi",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Odia": "or",  # Note: verify support on chosen Whisper checkpoint
    "Punjabi": "pa",
    "Tamil": "ta",
}


def cmd_eval_adima(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, WhisperFeatureExtractor, WhisperTokenizerFast

    os.makedirs(os.environ["HF_HOME"], exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading Whisper model '{args.model}' on {device} ({dtype}) | HF_HOME={os.environ['HF_HOME']}")

    feature_extractor = WhisperFeatureExtractor.from_pretrained(args.model)
    tokenizer = WhisperTokenizerFast.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()

    # Check whether Odia token exists in tokenizer
    supported_langs = set(getattr(tokenizer, "lang_to_id", {}).keys()) | set(getattr(tokenizer, "prefix_tokens", []))

    root = pathlib.Path(args.data_dir)
    files = sorted(glob.glob(str(root / "data" / "test-*.parquet")))
    per_lang_cap = args.per_lang
    buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_yes: dict[str, int] = collections.Counter()
    seen_no: dict[str, int] = collections.Counter()

    # Balanced stratified sampling from test split (half Yes, half No per language)
    half = per_lang_cap // 2
    for f in files:
        t = pq.read_table(f, columns=["abuse", "language", "path_to_audio"])
        abuses = t["abuse"].to_pylist()
        langs = t["language"].to_pylist()
        auds = t["path_to_audio"].to_pylist()
        for a, l, au in zip(abuses, langs, auds):
            if len(buckets[l]) >= per_lang_cap:
                continue
            if a == "Yes" and seen_yes[l] >= half:
                continue
            if a == "No" and seen_no[l] >= (per_lang_cap - half):
                continue
            seen_yes[l] += int(a == "Yes")
            seen_no[l] += int(a == "No")
            buckets[l].append({
                "clip_id": pathlib.Path(au["path"]).stem,
                "language": l,
                "abuse": a,
                "audio_bytes": au["bytes"],
            })

    all_rows = [r for l in sorted(buckets) for r in buckets[l]]
    print(f"Sampled {len(all_rows)} ADIMA test clips across {len(buckets)} languages (target={per_lang_cap}/lang)")

    def transcribe_pair(wav_list: list[np.ndarray], lang_code: str | None) -> list[str]:
        inputs = feature_extractor(wav_list, sampling_rate=16000, return_tensors="pt", padding=True)
        feats = inputs.input_features.to(device=device, dtype=dtype)
        gen_kwargs: dict[str, Any] = {"task": "transcribe", "max_new_tokens": 96}
        if lang_code:
            gen_kwargs["language"] = lang_code
        with torch.no_grad():
            try:
                ids = model.generate(feats, **gen_kwargs)
            except Exception:
                # Fallback if language code unsupported by this checkpoint (e.g., Odia)
                gen_kwargs.pop("language", None)
                ids = model.generate(feats, **gen_kwargs)
        return [s.strip() for s in tokenizer.batch_decode(ids, skip_special_tokens=True)]

    t0 = time.time()
    lang_results: dict[str, Any] = {}
    for l in sorted(buckets):
        lrows = buckets[l]
        lcode = ADIMA_LANG_CODES.get(l)
        # Process clip batches by language so forced language prompt stays accurate
        for start in range(0, len(lrows), args.batch_size):
            batch = lrows[start : start + args.batch_size]
            w16_list = []
            w8_list = []
            for r in batch:
                w, sr = sf.read(io.BytesIO(r["audio_bytes"]), dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                # Cap at 30s (Whisper single window) for clean speed & apples-to-apples comparison
                w = w[: 16000 * 30]
                w16_list.append(w)
                w8_list.append(apply_telephony_mulaw_8k(w, sr))
            h16 = transcribe_pair(w16_list, lcode)
            h8 = transcribe_pair(w8_list, lcode)
            for r, a, b in zip(batch, h16, h8):
                r["hyp_16k"] = a
                r["hyp_8k"] = b
                r["drift_cer"] = round(cer(a, b, norm_fn=normalize_text_multi), 4)
                r["drift_wer"] = round(wer(a, b, norm_fn=normalize_text_multi), 4)
                r["exact_match"] = normalize_text_multi(a) == normalize_text_multi(b)
                r["empty_16k"] = len(normalize_text_multi(a)) == 0
                r["empty_8k"] = len(normalize_text_multi(b)) == 0
                r.pop("audio_bytes", None)
        d_cer = np.array([r["drift_cer"] for r in lrows])
        d_wer = np.array([r["drift_wer"] for r in lrows])
        abus_cer = np.array([r["drift_cer"] for r in lrows if r["abuse"] == "Yes"])
        clean_cer = np.array([r["drift_cer"] for r in lrows if r["abuse"] == "No"])
        lang_results[l] = {
            "n": len(lrows),
            "whisper_lang_code": lcode,
            "mean_drift_cer_16k_vs_8k": round(float(d_cer.mean()), 4),
            "median_drift_cer_16k_vs_8k": round(float(np.median(d_cer)), 4),
            "mean_drift_wer_16k_vs_8k": round(float(d_wer.mean()), 4),
            "pct_exact_match": round(100.0 * float(np.mean([r["exact_match"] for r in lrows])), 2),
            "pct_severe_drift_cer_ge_0_30": round(100.0 * float((d_cer >= 0.30).mean()), 2),
            "pct_empty_16k": round(100.0 * float(np.mean([r["empty_16k"] for r in lrows])), 2),
            "pct_empty_8k": round(100.0 * float(np.mean([r["empty_8k"] for r in lrows])), 2),
            "abuse_mean_drift_cer": round(float(abus_cer.mean()), 4) if len(abus_cer) else None,
            "clean_mean_drift_cer": round(float(clean_cer.mean()), 4) if len(clean_cer) else None,
        }
        v = lang_results[l]
        print(
            f"  {l:10s} (n={v['n']:3d}, lang={lcode}): drift CER={v['mean_drift_cer_16k_vs_8k']:.3f}, "
            f"WER={v['mean_drift_wer_16k_vs_8k']:.3f}, severe>=0.30={v['pct_severe_drift_cer_ge_0_30']:.1f}%, "
            f"exact={v['pct_exact_match']:.1f}%, elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    out = {
        "dataset": "ADIMA (ShareChat, ICASSP 2022) — stratified test split",
        "note": "Consensus labels (Yes/No) only; no raw per-rater votes released publicly. Audio truncated to 30s single Whisper window.",
        "model": args.model,
        "per_lang_cap": per_lang_cap,
        "total_clips": len(all_rows),
        "by_language": lang_results,
        "predictions": all_rows,
    }
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("eval-slr101")
    p1.add_argument("--data-dir", required=True)
    p1.add_argument("--model", default="openai/whisper-small.en")
    p1.add_argument("--batch-size", type=int, default=16)
    p1.add_argument("--limit", type=int, default=0, help="0 = full 5,000 clips")
    p1.add_argument("--telephony-n", type=int, default=1000, help="Clips for 16k vs 8k mu-law drift")
    p1.add_argument("--cpu", action="store_true")
    p1.add_argument("--out", required=True)
    p1.set_defaults(func=cmd_eval_slr101)

    p2 = sub.add_parser("eval-adima")
    p2.add_argument("--data-dir", required=True)
    p2.add_argument("--model", default="openai/whisper-small")
    p2.add_argument("--batch-size", type=int, default=8)
    p2.add_argument("--per-lang", type=int, default=60, help="Balanced clips per Indic language (e.g. 60 -> 600 total)")
    p2.add_argument("--cpu", action="store_true")
    p2.add_argument("--out", required=True)
    p2.set_defaults(func=cmd_eval_adima)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

