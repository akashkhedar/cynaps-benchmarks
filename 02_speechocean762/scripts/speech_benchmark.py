"""
Speech & Voice AI multi-rater benchmark suite for Cynaps:
  1. analyze-slr101  - Full 5,000-clip x 5-expert reliability analysis on speechocean762
                       (sentence, word, and phoneme levels + adult vs child stratification)
  2. inspect-adima   - Exact language/duration/balance audit of local ADIMA Indic dataset
"""

from __future__ import annotations

import argparse
import collections
import glob
import io
import json
import math
import pathlib
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy import stats


# ---------------------------------------------------------------------------
# Pure statistical primitives (exact definitions, zero black boxes)
# ---------------------------------------------------------------------------

def fleiss_kappa(matrix: np.ndarray) -> dict[str, float]:
    """
    Exact Fleiss (1971) kappa for N items x K categories, constant raters m per item.
    """
    N, K = matrix.shape
    row_sums = matrix.sum(axis=1)
    m = float(row_sums[0])
    if not np.all(row_sums == row_sums[0]) or m < 2 or N == 0:
        raise ValueError("fleiss_kappa requires constant rater count >= 2 and N > 0")

    p_j = matrix.sum(axis=0) / (N * m)
    P_i = ((matrix * matrix).sum(axis=1) - m) / (m * (m - 1.0))
    P_bar = float(P_i.mean())
    P_e = float((p_j * p_j).sum())
    denom = 1.0 - P_e
    kappa = 1.0 if denom == 0 else (P_bar - P_e) / denom
    # Fleiss, Nee & Landis (1979) null variance
    sum_p2 = P_e
    sum_p3 = float((p_j ** 3).sum())
    var_0 = (2.0 / (N * m * (m - 1.0))) * ((sum_p2 - (2.0 * m - 3.0) * (sum_p2 ** 2) + 2.0 * (m - 2.0) * sum_p3) / (denom ** 2)) if denom > 0 else 0.0
    se = math.sqrt(max(var_0, 0.0))
    z = (kappa / se) if se > 0 else 0.0
    return {
        "kappa": round(float(kappa), 4),
        "p_obs": round(P_bar, 4),
        "p_exp": round(P_e, 4),
        "se_null": round(se, 5),
        "z": round(z, 2),
        "n_items": int(N),
        "n_raters": int(m),
        "n_categories": int(K),
    }


def krippendorff_alpha_interval(ratings: np.ndarray) -> float:
    """
    Exact Krippendorff's alpha for interval data, shape (N items, m raters), no NaNs.
    Formula: alpha = 1 - D_o / D_e
    """
    N, m = ratings.shape
    # Observed disagreement: mean squared diff over all within-item pairs
    # For each row i, sum_{r!=s} (x_{ir} - x_{is})^2 = 2 * m * sum (x_{ir} - mean_i)^2
    row_means = ratings.mean(axis=1, keepdims=True)
    within_ss = ((ratings - row_means) ** 2).sum()
    D_o = (2.0 * within_ss) / (N * (m - 1.0))

    # Expected disagreement: variance across all N*m ratings * 2 * total/(total-1)
    flat = ratings.ravel()
    total = flat.size
    total_ss = ((flat - flat.mean()) ** 2).sum()
    D_e = (2.0 * total_ss) / (total - 1.0)
    if D_e == 0:
        return 1.0
    return round(float(1.0 - D_o / D_e), 4)


def icc_2_1_and_2_k(ratings: np.ndarray) -> dict[str, float]:
    """
    Shrout & Fleiss (1979) two-way random effects, absolute agreement:
      ICC(2,1) single rater, ICC(2,k) average of k raters.
    ratings shape: (N subjects/clips, k raters).
    """
    N, k = ratings.shape
    grand_mean = ratings.mean()
    row_means = ratings.mean(axis=1)
    col_means = ratings.mean(axis=0)

    ssr = k * np.sum((row_means - grand_mean) ** 2)
    ssc = N * np.sum((col_means - grand_mean) ** 2)
    sst = np.sum((ratings - grand_mean) ** 2)
    sse = sst - ssr - ssc

    msr = ssr / (N - 1)
    msc = ssc / (k - 1)
    mse = sse / ((N - 1) * (k - 1))

    icc_2_1 = (msr - mse) / (msr + (k - 1) * mse + (k / N) * (msc - mse))
    icc_2_k = (msr - mse) / (msr + (msc - mse) / N)
    return {
        "icc_2_1": round(float(icc_2_1), 4),
        "icc_2_k": round(float(icc_2_k), 4),
        "msr": round(float(msr), 4),
        "msc": round(float(msc), 4),
        "mse": round(float(mse), 4),
        "rater_means": [round(float(x), 3) for x in col_means],
    }


def landis_koch(val: float) -> str:
    if val < 0:
        return "Poor"
    if val <= 0.20:
        return "Slight"
    if val <= 0.40:
        return "Fair"
    if val <= 0.60:
        return "Moderate"
    if val <= 0.80:
        return "Substantial"
    return "Almost Perfect"


def bin_0_10_to_3(arr: np.ndarray) -> np.ndarray:
    """
    Operational 3-tier pronunciation rubric:
      0 = Needs work (0..5)
      1 = Acceptable (6..8)
      2 = Strong (9..10)
    """
    return np.where(arr <= 5, 0, np.where(arr <= 8, 1, 2))


def bin_0_10_to_pass_fail(arr: np.ndarray, cutoff: int = 7) -> np.ndarray:
    return (arr >= cutoff).astype(int)


def counts_matrix(labels: np.ndarray, n_cats: int) -> np.ndarray:
    N = labels.shape[0]
    mat = np.zeros((N, n_cats), dtype=np.float64)
    for c in range(n_cats):
        mat[:, c] = (labels == c).sum(axis=1)
    return mat


def compute_dim_metrics(arr: np.ndarray, is_completeness: bool = False) -> dict[str, Any]:
    """Compute complete multi-rater metrics for shape (N, 5)."""
    arr_int = np.rint(arr).astype(int)
    spread = arr.max(axis=1) - arr.min(axis=1)
    stds = arr.std(axis=1, ddof=0)
    means = arr.mean(axis=1)

    # Pairwise Spearman & Pearson across the 5 experts
    pair_spearman = []
    pair_pearson = []
    exact_pair_agree = []
    within1_pair_agree = []
    k = arr.shape[1]
    for i in range(k):
        for j in range(i + 1, k):
            a, b = arr[:, i], arr[:, j]
            if np.std(a) > 0 and np.std(b) > 0:
                pair_spearman.append(float(stats.spearmanr(a, b).statistic))
                pair_pearson.append(float(stats.pearsonr(a, b).statistic))
            exact_pair_agree.append(float(np.mean(arr_int[:, i] == arr_int[:, j])))
            within1_pair_agree.append(float(np.mean(np.abs(a - b) <= 1.0)))

    out: dict[str, Any] = {
        "n_clips": int(arr.shape[0]),
        "overall_mean": round(float(arr.mean()), 3),
        "overall_std": round(float(arr.std()), 3),
        "mean_within_clip_std": round(float(stds.mean()), 3),
        "mean_clip_spread": round(float(spread.mean()), 3),
        "pct_unanimous_exact": round(100.0 * float((spread == 0).mean()), 2),
        "pct_spread_ge_2": round(100.0 * float((spread >= 2).mean()), 2),
        "pct_spread_ge_3": round(100.0 * float((spread >= 3).mean()), 2),
        "pct_spread_ge_4": round(100.0 * float((spread >= 4).mean()), 2),
        "pct_spread_ge_5": round(100.0 * float((spread >= 5).mean()), 2),
        "max_spread": round(float(spread.max()), 2),
        "pairwise_exact_agree_pct": round(100.0 * float(np.mean(exact_pair_agree)), 2),
        "pairwise_within_1pt_pct": round(100.0 * float(np.mean(within1_pair_agree)), 2),
        "mean_pairwise_spearman": round(float(np.mean(pair_spearman)), 4) if pair_spearman else None,
        "mean_pairwise_pearson": round(float(np.mean(pair_pearson)), 4) if pair_pearson else None,
        "krippendorff_alpha_interval": krippendorff_alpha_interval(arr),
        "icc": icc_2_1_and_2_k(arr),
    }

    if is_completeness:
        # completeness in scores-detail.json is 0.0..1.0
        binary = (arr >= 1.0).astype(int)
        fk = fleiss_kappa(counts_matrix(binary, 2))
        out["fleiss_kappa_perfect_vs_incomplete"] = {**fk, "band": landis_koch(fk["kappa"])}
        out["pct_any_rater_incomplete"] = round(100.0 * float((arr.min(axis=1) < 1.0).mean()), 2)
        out["pct_split_incomplete"] = round(100.0 * float(((arr.min(axis=1) < 1.0) & (arr.max(axis=1) >= 1.0)).mean()), 2)
    else:
        arr_clipped = np.clip(arr_int, 0, 10)
        fk_exact = fleiss_kappa(counts_matrix(arr_clipped, 11))
        fk_3 = fleiss_kappa(counts_matrix(bin_0_10_to_3(arr_clipped), 3))
        fk_pass7 = fleiss_kappa(counts_matrix(bin_0_10_to_pass_fail(arr_clipped, 7), 2))
        fk_pass8 = fleiss_kappa(counts_matrix(bin_0_10_to_pass_fail(arr_clipped, 8), 2))
        out["fleiss_kappa_exact_0_10"] = {**fk_exact, "band": landis_koch(fk_exact["kappa"])}
        out["fleiss_kappa_3tier_0_5__6_8__9_10"] = {**fk_3, "band": landis_koch(fk_3["kappa"])}
        out["fleiss_kappa_binary_pass_ge7"] = {**fk_pass7, "band": landis_koch(fk_pass7["kappa"])}
        out["fleiss_kappa_binary_pass_ge8"] = {**fk_pass8, "band": landis_koch(fk_pass8["kappa"])}
        # How often a clip crosses the >=7 pass/fail threshold among the 5 experts
        pass_sum = (arr_clipped >= 7).sum(axis=1)
        out["pct_split_pass_fail_ge7"] = round(100.0 * float(((pass_sum > 0) & (pass_sum < 5)).mean()), 2)
        pass8_sum = (arr_clipped >= 8).sum(axis=1)
        out["pct_split_pass_fail_ge8"] = round(100.0 * float(((pass8_sum > 0) & (pass8_sum < 5)).mean()), 2)
        # Hardest examples (highest spread)
        out["low_agreement_pct_ge3"] = out["pct_spread_ge_3"]
    return out


# ---------------------------------------------------------------------------
# Subcommand 1: analyze-slr101
# ---------------------------------------------------------------------------

def cmd_analyze_slr101(args: argparse.Namespace) -> None:
    root = pathlib.Path(args.data_dir)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    details = json.loads((root / "scores-detail.json").read_text(encoding="utf-8"))
    print(f"Loaded scores-detail.json: {len(details)} utterances")

    # Join speaker metadata (age, gender, split, text) from parquets
    meta: dict[str, dict[str, Any]] = {}
    for split, fn in [("train", "train-00000-of-00001.parquet"), ("test", "test-00000-of-00001.parquet")]:
        t = pq.read_table(root / fn, columns=["speaker", "gender", "age", "text", "audio"])
        spk = t["speaker"].to_pylist()
        gen = t["gender"].to_pylist()
        age = t["age"].to_pylist()
        txt = t["text"].to_pylist()
        aud = t["audio"].to_pylist()
        for i in range(len(spk)):
            uid = pathlib.Path(aud[i]["path"]).stem
            meta[uid] = {
                "split": split,
                "speaker": spk[i],
                "gender": gen[i],
                "age": int(age[i]),
                "text": txt[i],
            }

    uids = sorted(u for u in details.keys() if u in meta)
    print(f"Matched {len(uids)} utterances with Parquet metadata")

    # Verify rater counts
    dims = ["accuracy", "fluency", "prosodic", "completeness"]
    arrays = {d: np.array([details[u][d] for u in uids], dtype=np.float64) for d in dims}
    ages = np.array([meta[u]["age"] for u in uids])
    genders = np.array([meta[u]["gender"] for u in uids])
    is_child = ages < 18

    print(f"Speakers age breakdown: Child (<18) clips={int(is_child.sum())}, Adult (>=18) clips={int((~is_child).sum())}")

    sentence_metrics = {}
    for d in dims:
        sentence_metrics[d] = compute_dim_metrics(arrays[d], is_completeness=(d == "completeness"))

    # Adult vs Child stratification
    strata = {}
    for label, mask in [("child_lt18", is_child), ("adult_ge18", ~is_child)]:
        strata[label] = {
            "n_clips": int(mask.sum()),
            "age_range": [int(ages[mask].min()), int(ages[mask].max())],
            "metrics": {d: compute_dim_metrics(arrays[d][mask], is_completeness=(d == "completeness")) for d in ["accuracy", "fluency", "prosodic"]},
        }

    # Word-level & phoneme-level disagreement (exact VinDr-CXR twin!)
    n_words = 0
    word_acc_rows = []
    word_stress_rows = []
    word_phone_exact_unanimous = 0
    word_any_error_flagged = 0
    word_error_split = 0  # >=1 rater flagged an error, but NOT all 5 agreed on exact phoneme annotation string
    word_flagged_any_vs_clean_split = 0  # some flagged clean, some flagged error
    phone_error_type_counts = collections.Counter()
    rater_phone_error_counts = [0, 0, 0, 0, 0]

    for u in uids:
        for w in details[u]["words"]:
            n_words += 1
            word_acc_rows.append(w["accuracy"])
            word_stress_rows.append(w["stress"])
            ph_list = w["phones"]
            ref = w["ref-phones"].strip()
            unique_ph = set(p.strip() for p in ph_list)
            if len(unique_ph) == 1:
                word_phone_exact_unanimous += 1
            flagged = [p.strip() != ref for p in ph_list]
            for r_i, fl in enumerate(flagged):
                if fl:
                    rater_phone_error_counts[r_i] += 1
            if any(flagged):
                word_any_error_flagged += 1
                if len(unique_ph) > 1:
                    word_error_split += 1
                if not all(flagged):
                    word_flagged_any_vs_clean_split += 1
            # Track symbol types across all 5 annotations
            for p in ph_list:
                if "{" in p:
                    phone_error_type_counts["flawed_brace"] += 1
                if "(" in p:
                    phone_error_type_counts["wrong_paren"] += 1
                if "[" in p:
                    phone_error_type_counts["inserted_bracket"] += 1

    wa = np.array(word_acc_rows, dtype=np.float64)
    ws = np.array(word_stress_rows, dtype=np.float64)
    wa_clean = np.all(wa == 10.0, axis=1)
    ws_clean = np.all(ws == 10.0, axis=1)
    wa_bin = (wa < 10.0).astype(int)
    ws_bin = (ws < 10.0).astype(int)

    word_level = {
        "n_words": n_words,
        "accuracy_unanimous_perfect_pct": round(100.0 * float(wa_clean.mean()), 2),
        "accuracy_any_rater_deducted": int((~wa_clean).sum()),
        "accuracy_fleiss_kappa_error_binary": fleiss_kappa(counts_matrix(wa_bin, 2)),
        "accuracy_krippendorff_alpha": krippendorff_alpha_interval(wa),
        "stress_unanimous_perfect_pct": round(100.0 * float(ws_clean.mean()), 2),
        "stress_any_rater_deducted": int((~ws_clean).sum()),
        "stress_fleiss_kappa_error_binary": fleiss_kappa(counts_matrix(ws_bin, 2)),
        "phones_unanimous_exact_match_pct": round(100.0 * word_phone_exact_unanimous / n_words, 2),
        "phones_any_error_flagged_count": word_any_error_flagged,
        "phones_any_error_flagged_pct": round(100.0 * word_any_error_flagged / n_words, 2),
        "phones_error_words_exact_split_count": word_error_split,
        "phones_error_words_exact_split_pct": round(100.0 * word_error_split / word_any_error_flagged, 2),
        "phones_error_vs_clean_split_count": word_flagged_any_vs_clean_split,
        "phones_error_vs_clean_split_pct": round(100.0 * word_flagged_any_vs_clean_split / word_any_error_flagged, 2),
        "phone_error_symbol_counts_all_5_raters": dict(phone_error_type_counts),
        "per_rater_words_flagged_count": rater_phone_error_counts,
        "per_rater_words_flagged_pct": [round(100.0 * c / n_words, 2) for c in rater_phone_error_counts],
    }

    # Pull top 10 highest-disagreement clips (anonymized ID + scores + text)
    acc_arr = arrays["accuracy"]
    flu_arr = arrays["fluency"]
    pro_arr = arrays["prosodic"]
    spread_sum = (
        (acc_arr.max(axis=1) - acc_arr.min(axis=1))
        + (flu_arr.max(axis=1) - flu_arr.min(axis=1))
        + (pro_arr.max(axis=1) - pro_arr.min(axis=1))
    )
    top_idx = np.argsort(-spread_sum)[:10]
    extreme_splits = []
    for idx in top_idx:
        u = uids[idx]
        extreme_splits.append({
            "utt_id": u,
            "age": meta[u]["age"],
            "gender": meta[u]["gender"],
            "text": meta[u]["text"],
            "accuracy": [float(x) for x in acc_arr[idx]],
            "fluency": [float(x) for x in flu_arr[idx]],
            "prosodic": [float(x) for x in pro_arr[idx]],
            "total_spread_sum": float(spread_sum[idx]),
        })

    # Rater strictness bias table (mean score per expert index 0..4)
    rater_bias = {}
    for d in ["accuracy", "fluency", "prosodic"]:
        rater_bias[d] = {
            f"E{r+1}": round(float(arrays[d][:, r].mean()), 3) for r in range(5)
        }

    result = {
        "dataset": "speechocean762 (OpenSLR SLR101 + jimbozhang/speechocean762 scores-detail.json)",
        "citation": "Zhang et al., Interspeech 2021",
        "license": "CC BY 4.0",
        "n_clips": len(uids),
        "n_raters_per_clip": 5,
        "total_sentence_ratings_per_dim": len(uids) * 5,
        "total_sentence_ratings_all_4_dims": len(uids) * 5 * 4,
        "speakers": {
            "total": len(set(meta[u]["speaker"] for u in uids)),
            "child_lt18_clips": int(is_child.sum()),
            "adult_ge18_clips": int((~is_child).sum()),
            "gender_counts": dict(collections.Counter(genders.tolist())),
        },
        "sentence_level": sentence_metrics,
        "rater_strictness_means": rater_bias,
        "strata_adult_vs_child": strata,
        "word_and_phoneme_level": word_level,
        "top_10_extreme_split_clips": extreme_splits,
    }

    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")

    # Crisp stdout summary
    print("\n=== SENTENCE-LEVEL MULTI-EXPERT RELIABILITY (5,000 clips x 5 experts) ===")
    for d in ["accuracy", "fluency", "prosodic", "completeness"]:
        m = sentence_metrics[d]
        print(
            f"  {d:12s}: mean={m['overall_mean']:.2f} sd={m['overall_std']:.2f} "
            f"ICC(2,1)={m['icc']['icc_2_1']:.4f} ICC(2,k)={m['icc']['icc_2_k']:.4f} "
            f"alpha={m['krippendorff_alpha_interval']:.4f} "
            f"unanimous={m['pct_unanimous_exact']:.1f}% "
            f"spread>=2={m['pct_spread_ge_2']:.1f}% spread>=3={m['pct_spread_ge_3']:.1f}% spread>=4={m['pct_spread_ge_4']:.1f}%"
        )
        if d != "completeness":
            print(
                f"                Fleiss exact={m['fleiss_kappa_exact_0_10']['kappa']:.4f} ({m['fleiss_kappa_exact_0_10']['band']}), "
                f"3-tier={m['fleiss_kappa_3tier_0_5__6_8__9_10']['kappa']:.4f} ({m['fleiss_kappa_3tier_0_5__6_8__9_10']['band']}), "
                f"pass>=7={m['fleiss_kappa_binary_pass_ge7']['kappa']:.4f} (split={m['pct_split_pass_fail_ge7']:.1f}%), "
                f"pass>=8={m['fleiss_kappa_binary_pass_ge8']['kappa']:.4f} (split={m['pct_split_pass_fail_ge8']:.1f}%)"
            )
            print(f"                Rater means: {m['icc']['rater_means']}  Pairwise r={m['mean_pairwise_pearson']:.4f}, rho={m['mean_pairwise_spearman']:.4f}")
        else:
            print(
                f"                Fleiss (1.0 vs <1.0)={m['fleiss_kappa_perfect_vs_incomplete']['kappa']:.4f} "
                f"(any incomplete={m['pct_any_rater_incomplete']:.2f}%, split={m['pct_split_incomplete']:.2f}%)"
            )

    print("\n=== ADULT vs CHILD STRATA (Accuracy) ===")
    for s_name in ["adult_ge18", "child_lt18"]:
        s = strata[s_name]
        am = s["metrics"]["accuracy"]
        print(
            f"  {s_name:10s} (n={s['n_clips']}, age {s['age_range'][0]}-{s['age_range'][1]}): "
            f"mean={am['overall_mean']:.2f} ICC(2,1)={am['icc']['icc_2_1']:.4f} alpha={am['krippendorff_alpha_interval']:.4f} "
            f"spread>=3={am['pct_spread_ge_3']:.1f}% split_pass>=7={am['pct_split_pass_fail_ge7']:.1f}%"
        )

    print("\n=== WORD & PHONEME-LEVEL DISAGREEMENT (VinDr-CXR twin!) ===")
    wl = word_level
    print(f"  Total words: {wl['n_words']:,}")
    print(f"  Word accuracy: unanimous perfect={wl['accuracy_unanimous_perfect_pct']}%, any deducted={wl['accuracy_any_rater_deducted']:,}, Fleiss(err)={wl['accuracy_fleiss_kappa_error_binary']['kappa']}, alpha={wl['accuracy_krippendorff_alpha']}")
    print(f"  Word stress:   unanimous perfect={wl['stress_unanimous_perfect_pct']}%, any deducted={wl['stress_any_rater_deducted']:,}, Fleiss(err)={wl['stress_fleiss_kappa_error_binary']['kappa']}")
    print(f"  Phoneme exact match (all 5 agree): {wl['phones_unanimous_exact_match_pct']}%")
    print(f"  Words with ANY phoneme error flagged: {wl['phones_any_error_flagged_count']:,} ({wl['phones_any_error_flagged_pct']}%)")
    print(f"  Among error-flagged words, EXACT phoneme annotation SPLIT: {wl['phones_error_words_exact_split_count']:,} ({wl['phones_error_words_exact_split_pct']}%)!")
    print(f"  Among error-flagged words, error-vs-clean SPLIT: {wl['phones_error_vs_clean_split_count']:,} ({wl['phones_error_vs_clean_split_pct']}%)!")
    print(f"  Per-rater words flagged (%): {wl['per_rater_words_flagged_pct']}")


# ---------------------------------------------------------------------------
# Subcommand 2: inspect-adima
# ---------------------------------------------------------------------------

def cmd_inspect_adima(args: argparse.Namespace) -> None:
    root = pathlib.Path(args.data_dir)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(glob.glob(str(root / "data" / "*.parquet")))
    lang_stats: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {"train": 0, "test": 0, "yes": 0, "no": 0, "durations": []}
    )
    sample_rates = collections.Counter()

    total_rows = 0
    for f in files:
        sp = "train" if "train-" in pathlib.Path(f).name else "test"
        t = pq.read_table(f, columns=["abuse", "language", "path_to_audio"])
        abuses = t["abuse"].to_pylist()
        langs = t["language"].to_pylist()
        auds = t["path_to_audio"].to_pylist()
        for a, l, au in zip(abuses, langs, auds):
            total_rows += 1
            d = lang_stats[l]
            d[sp] += 1
            d["yes" if a == "Yes" else "no"] += 1
            info = sf.info(io.BytesIO(au["bytes"]))
            sample_rates[info.samplerate] += 1
            d["durations"].append(info.duration)

    summary_langs = {}
    total_dur = 0.0
    for l in sorted(lang_stats):
        d = lang_stats[l]
        dur = np.array(d["durations"], dtype=np.float64)
        hrs = float(dur.sum() / 3600.0)
        total_dur += hrs
        summary_langs[l] = {
            "total": d["train"] + d["test"],
            "train": d["train"],
            "test": d["test"],
            "yes": d["yes"],
            "no": d["no"],
            "yes_pct": round(100.0 * d["yes"] / (d["train"] + d["test"]), 2),
            "hours": round(hrs, 2),
            "dur_mean_s": round(float(dur.mean()), 2),
            "dur_min_s": round(float(dur.min()), 2),
            "dur_max_s": round(float(dur.max()), 2),
        }

    out = {
        "dataset": "ADIMA (ShareChat, ICASSP 2022)",
        "note": "Public release provides adjudicated consensus labels (Yes/No) only — no raw per-annotator votes.",
        "total_clips": total_rows,
        "total_hours": round(total_dur, 2),
        "sample_rates": {str(k): int(v) for k, v in sample_rates.items()},
        "languages": summary_langs,
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"ADIMA total={total_rows} clips, {total_dur:.2f} hrs, sample_rates={dict(sample_rates)}")
    for l, v in summary_langs.items():
        print(f"  {l:10s}: n={v['total']:4d} (tr={v['train']:3d}/te={v['test']:3d}) Yes={v['yes_pct']:5.1f}%  {v['hours']:5.2f}h  dur={v['dur_mean_s']:.1f}s [{v['dur_min_s']:.1f}-{v['dur_max_s']:.1f}]")
    print(f"Saved -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("analyze-slr101")
    p1.add_argument("--data-dir", required=True)
    p1.add_argument("--out", required=True)
    p1.set_defaults(func=cmd_analyze_slr101)

    p2 = sub.add_parser("inspect-adima")
    p2.add_argument("--data-dir", required=True)
    p2.add_argument("--out", required=True)
    p2.set_defaults(func=cmd_inspect_adima)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
