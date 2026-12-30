Almost every Voice AI team I talk to runs the same QA loop: check Word Error Rate against a transcript, spot-check a handful of calls with one reviewer, and ship.

I wanted to know where both habits break on real multi-rater speech data. So for our second benchmark audit after our [VinDr-CXR radiology study](../../01_vindr_cxr/docs/vindr_cxr_multi_reader_audit.md), I pulled `speechocean762`: 5,000 English utterances read by 250 Mandarin-L1 speakers (ages 6 to 43, balanced 2,500 male / 2,500 female clips), where **every single clip** was scored independently by the same 5 trained experts (`100,000` sentence-level ratings across 4 dimensions, plus `31,816` word-level and phoneme-level annotations). I ran `openai/whisper-small.en` across all 5,000 clips, fixed a nasty digit-normalization bug that nearly skewed our child metrics, and simulated an ITU-T G.711 μ-law `8 kHz` telephony round-trip on 1,000 clips.

Short version: single-rater QA hides massive calibration drift, `WER = 0.0` misses roughly 1 in 8 failing clips, and narrowing audio to `8 kHz` changes more than 4 in 10 transcripts.

> **Disclosure:** This is a retrospective audit of the public `speechocean762` dataset (OpenSLR SLR101 audio and metadata paired with raw per-rater `scores-detail.json` from `jimbozhang/speechocean762`; Zhang et al., *Interspeech*, 2021; CC BY 4.0). **Cynaps did not recruit, train, or pay these 5 experts.** The corpus is Mandarin-L1 English read speech recorded in quiet conditions. It is **not** Indian English, conversational call-center audio, or live PSTN traffic. Our `8 kHz` G.711 μ-law pass is an ITU-T software telephony simulation (`16 kHz → 8 kHz μ-law → 16 kHz`), not live carrier recordings.

---

## 1. Five Experts, One Rubric, Very Different Answers

Before looking at Whisper, I measured how well the 5 human experts agreed with each other on the exact same audio.

At the sentence level (0–10 scales for Accuracy, Fluency, and Prosody; binary/0–1 scale for Completeness), here is what 25,000 ratings per dimension look like:

| Dimension | Mean (SD) | Mean Clip Spread | Spread ≥ 3 pts | Exact Fleiss' κ | Binary ≥ 7 κ | Split at ≥ 7 | Single-Rater ICC(2,1) | 5-Rater ICC(2,k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Accuracy | 7.608 (1.868) | 2.503 | 47.10% | 0.1520 | 0.4983 | 37.36% | **0.6048** | **0.8844** |
| Fluency | 7.662 (1.810) | 2.900 | 64.92% | 0.0449 | 0.3309 | 50.28% | **0.5138** | **0.8408** |
| Prosody | 7.352 (1.784) | 2.882 | 65.30% | 0.0457 | 0.3013 | 58.74% | **0.5125** | **0.8402** |
| Completeness | 0.994 (0.047) | 0.018 | 0.00% | 0.1703* | N/A | 8.20% | 0.4611 | 0.8105 |

*\*Binary perfect vs. incomplete Fleiss' κ.*

Unanimous exact agreement across all 5 experts happens on just **6.44%** of clips for Accuracy, **0.16%** for Fluency, and **0.12%** for Prosody. On Fluency and Prosody, roughly **two-thirds** of all clips have a spread of 3 points or more between the highest and lowest expert. Turn the continuous score into a simple pass/fail gate at `≥ 7/10`, and the 5 raters split on **37.36%** of clips for Accuracy, **50.28%** for Fluency, and **58.74%** for Prosody.

Completeness repeats the exact prevalence paradox we saw with `Edema` in [VinDr-CXR](../../01_vindr_cxr/docs/vindr_cxr_multi_reader_audit.md). Pairwise exact agreement is **99.70%**, and 91.68% of clips are unanimous, which looks great on a dashboard. Yet Fleiss' κ is only **0.1703** (observed agreement `96.36%` vs. chance `95.61%`, z = 4.15) because 99.4% of ratings are `1.0`. Almost every time someone flags an incomplete utterance (`416` clips, or `8.32%`), the other raters disagree (`410` clips, or `8.20%`, are splits).

The real surprise shows up when you inspect individual rater habits instead of just pooling them:

| Rater | Accuracy Mean | Fluency Mean | Prosody Mean | Words Flagged (`n = 31,816`) | % Words Flagged |
|---|---:|---:|---:|---:|---:|
| E1 | 8.062 | 8.313 | 8.191 | 4,151 | 13.05% |
| E2 | 7.469 | 8.076 | 7.694 | **10,912** | **34.30%** |
| E3 | 8.131 | 8.585 | 8.025 | 5,391 | 16.94% |
| E4 | 6.872 | 6.701 | 6.301 | 3,203 | 10.07% |
| E5 | 7.506 | 6.638 | 6.547 | **3,021** | **9.50%** |

![Inter-rater reliability, consensus ICC gain, and per-rater strictness offsets in speechocean762](../charts/01_rater_reliability_and_strictness.png)

Two distinct calibration failures sit right in that table:

1. **A ~2-point rubric offset on Fluency and Prosody.** Experts `E1`, `E2`, and `E3` sit around `8.08–8.59` on Fluency and `7.69–8.19` on Prosody. Experts `E4` and `E5` sit around `6.64–6.70` and `6.30–6.55`. If your QA queue randomly assigns a clip to `E3` vs. `E5`, Fluency moves by `1.947` points before the speaker opens their mouth.
2. **A 3.6× strictness gap on word-level error flags.** Across `31,816` words, `E2` flags **10,912 words (34.30%)** as containing a phoneme/pronunciation issue, while `E5` flags **3,021 words (9.50%)**. Notice that `E2` is actually *generous* on sentence-level Fluency (`8.076`) while flagging 3.6× more word errors than `E5`, who scores Fluency at `6.638`. Raters do not just differ on a single "harsh vs. lenient" slider. They weight different rubric axes completely differently.

At the word and phoneme level (`31,816` words total), exact disagreement is the default whenever anything sounds off:

- `13,169` words (`41.39%`) had a phoneme error flagged by at least one expert.
- Out of those `13,169` flagged words, **12,658 (`96.12%`)** had an exact phoneme-label split among the 5 raters.
- **11,536 (`87.60%`)** split even on the binary question of whether the word had an error at all versus being clean.
- Binary word-accuracy Fleiss' κ is **0.4054** (Krippendorff's α `0.5997`). Binary word-stress Fleiss' κ drops to **0.1141** (observed `91.99%` vs. chance `90.96%`).

This is why multi-rater aggregation matters. Pulling 5 independent ratings instead of 1 lifts **ICC(2,1) → ICC(2,k)** from **0.6048 → 0.8844** on Accuracy, **0.5138 → 0.8408** on Fluency, and **0.5125 → 0.8402** on Prosody. Averaging out idiosyncratic offsets turns noisy single scores into a usable evaluation signal.

### Adult vs. Child Speech: Agreement Collapses

Splitting the corpus by speaker age exposes the biggest gap in the entire human audit:

| Stratum | n Clips | Age Range | Accuracy Mean (SD) | Spread ≥ 3 | Binary ≥ 7 κ | Single-Rater ICC(2,1) | 5-Rater ICC(2,k) |
|---|---:|---|---:|---:|---:|---:|---:|
| Adult (≥ 18) | 2,560 | 19–43 | 7.272 (2.106) | 38.32% | 0.6110 | **0.7228** | **0.9288** |
| Child (< 18) | 2,440 | 6–15 | 7.960 (1.501) | 56.31% | 0.2066 | **0.3311** | **0.7122** |

On Adult clips, a single expert hits ICC(2,1) `0.7228` on Accuracy (`0.6471` Fluency, `0.6180` Prosody). On Child clips, Accuracy ICC(2,1) falls to **`0.3311`** (`0.2670` Fluency, `0.2881` Prosody). Exact 0–10 Fleiss' κ on Child Fluency (`-0.0024`) and Prosody (`-0.0037`) literally sits at chance.

Part of that drop is statistical range restriction: child scores cluster higher with tighter overall variance (`SD 1.501` vs. `2.106`). Part of it is real within-clip disagreement: child clips actually have *wider* rater spreads (`2.780` vs. `2.239`, with `56.31%` at spread `≥ 3` vs. `38.32%`). Extreme examples from the top splits:

- `000440035` (age 6, `"THREE SIX FOUR SIX"`): Accuracy `[8, 3, 7, 3, 8]`, Fluency `[9, 7, 9, 2, 9]`, Prosody `[9, 5, 8, 1, 9]`.
- `000440045` (age 6, `"EIGHT ZERO TWO"`): Accuracy `[9, 9, 5, 4, 9]`, Fluency `[9, 9, 9, 2, 9]`, Prosody `[9, 8, 8, 1, 9]`.

Even with 5 experts, child Accuracy only climbs to ICC(2,k) `0.7122`, still below a *single* expert on adult speech.

---

## 2. First Catching Our Own Bug: `"4913"` vs. `"FOUR NINE ONE THREE"`

Next, I ran `openai/whisper-small.en` across all 5,000 `16 kHz` utterances.

Before trusting a single number, I inspected the worst WER errors and immediately caught a classic ASR benchmark trap. In `speechocean762`, digit-string references are written as words: `"FOUR NINE ONE THREE"`. Whisper frequently emits numerals: `"4913"`. Under naive lowercase-and-strip-punctuation scoring, `"4913"` vs. `"FOUR NINE ONE THREE"` scores **WER = 1.00** (100% wrong) and **CER = 1.00**.

Worse, on utterance `010920044` (age 8, reference `FOUR NINE ONE THREE`):
- At `16 kHz`, Whisper emitted `"4913"` → raw WER `1.00`.
- At `8 kHz` μ-law, Whisper emitted `"Four, nine, one, three."` → raw WER `0.00`.
- Naive transcript-drift CER between `16 kHz` and `8 kHz` reported **`4.00` (400%)** for two identical transcripts.

In our 5,000-clip dataset, all **164** pure-digit utterances were spoken by children (`0` by adults), so skipping digit normalization selectively wrecked our child metrics. Adding digit-by-digit word expansion (`0–9 → zero..nine`) cleaned up the numbers immediately:

| Metric | Naive Normalization | Digit-Normalized (Fair) | Delta |
|---|---:|---:|---:|
| Overall mean WER (`n = 5,000`) | 28.93% | **26.25%** | -2.68 pp |
| `WER = 0.0` clips | 1,989 (39.78%) | **2,116 (42.32%)** | +127 clips |
| Child mean WER (`n = 2,440`) | 33.26% | **27.83%** | -5.43 pp |
| Child `-WER` vs. Accuracy Pearson r | 0.4003 | **0.4700** | +0.0697 |
| Telephony drift WER (`16k → 8k`, `n = 1,000`) | 30.89% → 33.62% (+8.84%) | **24.88% → 27.93% (+12.27%)** | +3.43 pp rel |

Every model number below uses the fair digit-normalized scorer.

---

## 3. Where `WER = 0.0` Goes Blind

Even with fair normalization, Whisper's Word Error Rate is a weak proxy for speech quality. Across all 5,000 clips, correlation between `-WER` and the 5-expert mean sits at:

- Accuracy: Pearson **r = 0.5325** (Spearman ρ = `0.5674`)
- Fluency: Pearson **r = 0.5054** (Spearman ρ = `0.5148`)
- Prosody: Pearson **r = 0.5149** (Spearman ρ = `0.5266`)

Whisper's own mean token log-probability confidence is even weaker (`r = 0.4690` for Accuracy, `0.4640` Fluency, `0.4741` Prosody).

More importantly, look at the **2,116 clips where Whisper got the transcript 100% right (`WER = 0.0`)**:

- **105 clips (`4.96%`)** had 5-expert Accuracy `< 7/10`.
- **123 clips (`5.81%`)** had Fluency `< 7/10`.
- **221 clips (`10.44%`)** had Prosody `< 7/10`.
- **257 clips (`12.15%`)** failed `< 7/10` on **at least one** dimension.

The sharpest example is utterance `012280016` (age 26, male). Reference: `REALITY IS NOT AS DRAMATIC`. Whisper output: `"Reality is not as dramatic."` (`WER = 0.0`, `CER = 0.0`). All five human experts scored pronunciation Accuracy at **`3.0 / 10`**, with zero disagreement (`spread = 0.0`). Fluency averaged `6.8/10` and Prosody `6.4/10`. Whisper's language model smoothly corrected the speaker's pronunciation into spotless text, completely erasing the failure.

If you run ASR-only regression tests on a voice tutor, interview bot, or pronunciation scorer, you pass that clip every single time.

![Whisper WER blind spots at WER=0.0 and correlation drop across disagreement and age strata](../charts/02_wer_blind_spots_and_strata.png)

Correlation also erodes right where human judgment is hardest and across younger speakers:

| Stratum | n Clips | Mean WER | `% WER = 0.0` | Mean Accuracy | `-WER` vs. Acc Pearson r | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|
| Low rater spread (`≤ 1`) | 887 | 40.14% | 31.12% | 6.652 | **0.5997** | 0.7256 |
| Mid rater spread (`2`) | 1,758 | 19.23% | 52.22% | 8.169 | 0.4862 | 0.4977 |
| High rater spread (`≥ 3`) | 2,355 | 26.27% | 39.15% | 7.549 | **0.4303** | 0.4711 |
| Adult (`≥ 18`) | 2,560 | 24.76% | 42.81% | 7.272 | **0.6714** | 0.6610 |
| Child (`< 18`) | 2,440 | 27.83% | 41.80% | 7.960 | **0.4700** | 0.4997 |

Notice the same pattern we hit in [VinDr-CXR](../../01_vindr_cxr/docs/vindr_cxr_multi_reader_audit.md): headline metrics look cleanest on easy, unanimous items and break down on disputed ones. On low-disagreement clips (`spread ≤ 1`), `-WER` tracks expert Accuracy at `r = 0.5997`. On high-disagreement clips (`spread ≥ 3`, nearly half the dataset at `2,355` clips), correlation drops to `r = 0.4303`. And from Adult to Child speech, it drops from `0.6714` to `0.4700`.

---

## 4. Telephony Drift: `16 kHz` Clean vs. `8 kHz` G.711 μ-Law

Most voice benchmarks evaluate on clean `16 kHz` audio. Most phone agents live on `8 kHz` G.711 μ-law. I ran a `1,000`-clip subset through an ITU-T G.711 8-bit μ-law round-trip (`16 kHz → 8 kHz μ-law → 16 kHz`, pure NumPy/SciPy resampling and companding) and re-ran `whisper-small.en` with identical settings.

| Metric (`n = 1,000`, fair digit-normalized) | Value |
|---|---:|
| Mean WER (`16 kHz` → `8 kHz` μ-law) | **24.88% → 27.93%** (+3.05 pp, **+12.27% rel**) |
| Mean CER (`16 kHz` → `8 kHz` μ-law) | 15.58% → 18.30% |
| Clips where transcript changed | **408 / 1,000 (40.8%)** |
| Non-digit subset changed (`n = 881`) | **42.22%** (WER 25.49% → 28.67%, drift CER 12.47%) |
| Mean CER between `16 kHz` and `8 kHz` transcripts | 12.59% |
| `16 kHz` vs. `8 kHz` WER correlation | Pearson **r = 0.7969** (Spearman ρ = 0.8252) |
| Clean `WER = 0.0` at `16 kHz` that broke at `8 kHz` | **57 / 430 (13.26%)** |
| Catastrophic flips (`WER < 0.5` → `WER ≥ 1.0`) | **14 clips** |

On paper, a `+3.05` percentage point WER bump looks modest. Underneath that average, **40.8%** of transcripts changed (even higher, **42.22%**, when stripping out all 119 clips with any digit word or numeral), **13.26%** of previously spotless `WER = 0.0` utterances broke, and **14 clips** jumped from mostly right (`< 0.5` WER) to completely wrong (`≥ 1.0` WER).

![Fair WER drift, transcript changes, and concrete 16 kHz vs 8 kHz G.711 mu-law flips](../charts/03_telephony_drift_16k_vs_8k.png)

A few real flips from the top-10 drift list show why aggregate deltas understate production risk:

- **`011970004`** (age 7, ref `JACK CAN PAIN THE DEER`): `16 kHz` transcribed `"Check. Compensate."` (`WER 1.00`); `8 kHz` hallucinated **`"I'm going to kill the deer."`** (`WER 0.80`, drift CER `1.267`). That is a lower WER on paper and a far worse hallucination in production.
- **`000530027`** (age 6, ref `THREE THREE NINE`): `16 kHz` transcribed `"639"` (`WER 0.333`); `8 kHz` turned it into **`"CC9."`** (`WER 1.00`, drift CER `1.00`). Even after digit normalization, μ-law quantization wipes out short plosives and fricatives inside digit strings.
- **`000480014`** (age 6, ref `JOHN CAN SEE THE SHEEP`): `16 kHz` gave `"I'm not going to do anything."` (`WER 1.20`); `8 kHz` gave `"You're all passing the whole ship."` (`WER 1.00`, drift CER `0.957`).
- **`014390163`** (age 6, ref `BUT WHAT CAN ONE DO`): spotless `"But what can one do?"` at `16 kHz` (`WER 0.00`), flipped to `"But what kind of money do you have?"` at `8 kHz` (`WER 1.00`, drift CER `0.933`).

The pattern mirrors what we saw with DICOM-vs-PNG windowing drift (`r = 0.7460`) in chest X-rays: eval benchmarks silently fail when your test preprocessing does not match your production signal path.

---

## What I Would Take Away (and What I Wouldn't Claim)

**Practical takeaways:**
- **Never trust a single uncalibrated rater.** On subjective dimensions like Fluency and Prosody, a single rater's ICC sits near `0.51`, and individual raters can carry ~2-point rubric offsets or 3.6× word-flagging gaps. Measure per-rater bias and pull overlap where disagreements matter.
- **Stop using `WER = 0.0` as a pass gate.** Whisper's language model masks pronunciation failures on `12.15%` of exact-match transcripts, and naive text normalization silently corrupts digit-heavy subsets.
- **Eval on your actual codec.** A clean `16 kHz` pass misses `40.8%` transcript changes and `13.26%` zero-WER regressions introduced by `8 kHz` G.711 μ-law alone.

**Honest limitations:**
- **Retrospective public data.** Cynaps did not recruit or pay the 5 `speechocean762` experts. This tests evaluation math and failure modes on real human ratings, not a live Cynaps annotation queue.
- **Domain gap.** `speechocean762` is read Mandarin-L1 English in quiet rooms. Do **not** generalize exact error rates to Indian English, regional Indic languages, spontaneous multi-turn conversation, or noisy PSTN lines with packet loss and jitter.
- **Simulated telephony.** Our `8 kHz` pass models G.711 μ-law bandwidth limiting and 8-bit quantization only, without echo, codec transcoding chains, or VoIP dropouts.
- **One open-source ASR model.** All model runs used `openai/whisper-small.en` as a transparent baseline, not commercial streaming ASR APIs or dedicated GOP/pronunciation scorers.

---

## Citation & Artifacts

- **Dataset:** Zhang, J., et al. (2021). *speechocean762: An Open-Source Non-Native English Speech Corpus for Pronunciation Assessment.* *Proc. Interspeech 2021*. (OpenSLR SLR101 + `jimbozhang/speechocean762`, CC BY 4.0.)
- **Related audit:** [Multi-Reader Disagreement, Threshold Miscalibration, and Windowing Drift in Chest X-Ray AI](../../01_vindr_cxr/docs/vindr_cxr_multi_reader_audit.md)
- **Repository artifacts:** `outputs/slr101_rater_stats.json` (human agreement, strictness, adult/child and word/phoneme breakdowns), `outputs/slr101_benchmark_analysis.json` (fair digit-normalized Whisper eval and telephony drift), `outputs/slr101_whisper_eval.json` (per-utterance predictions), and `scripts/speech_model_eval.py`.
