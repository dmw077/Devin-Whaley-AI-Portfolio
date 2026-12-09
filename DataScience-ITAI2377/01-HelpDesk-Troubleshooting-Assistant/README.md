# IT Help Desk Troubleshooting Assistant (ITAI 2377 Final Project)

**Author:** Devin Whaley — Houston City College  
**Live Verified Colab Notebook:** [Open in Google Colab](https://colab.research.google.com/drive/1w2-ib4tKsI4RKU6HpPy84M_2Qutf6mIY?usp=sharing)  
**Full Technical Report:** [FN_Devin_Whaley_ITAI2377.pdf](docs/FN_Devin_Whaley_ITAI2377.pdf)

---

## Problem Statement

New Tier 1 help desk technicians and interns need to route incoming tickets and find a working fix while the caller is still on the line. Most fixes already live in old resolved tickets, but keyword search only matches exact words—so a ticket saying *"can't get on the Wi-Fi"* misses a resolved ticket titled *"wireless authentication failure."*

This project builds a retrieval-based IT help desk troubleshooting assistant using only public data and free tools (no generative LLM, no paid APIs, no API keys). A technician enters a problem in plain English and gets back:

1. The **top 3 most similar resolved tickets** with similarity scores and agent fix steps.
2. A **suggested routing queue** (from the top match) plus a **device/OS flag**.
3. An **urgency score (0 to 1)** computed from the user's own phrasing.
4. **Automatic PII redaction** before any query or ticket is indexed, displayed, or logged.

---

## Approach & Methodology

### 1. Data Collection & Preprocessing
- **Source corpus:** [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) on Hugging Face (61,765 raw rows) scoped to English tickets in four IT queues (`Technical Support`, `Product Support`, `IT Support`, `Service Outages and Maintenance` → 17,893 rows).
- **Tier 1 Supplement (`data/tier1_supplement_60.json`):** 60 hand-written resolved tickets (10 each for VPN, printers, MFA/login, Outlook/email, passwords, and Wi-Fi) tagged `source = synthetic_kb` to fill classic Tier 1 gaps that made up < 3% of the public corpus.
- **Synthetic SLA Layer:** Seeded (`seed=42`) creation timestamps over 18 months and log-normal resolution hours scaled by priority (median 8 h high / 24 h medium / 72 h low; ~4% open).
- **Leakage-Safe Cleaning Pipeline:**
  - Version-guarded regex PII redaction (`[EMAIL]`, `[IP]`, `[PHONE]`, `[MAC]`) plus template-slot normalization (`[NAME]`, `[ACCOUNT]`, `[PHONE]`, `[EMAIL]`).
  - Boilerplate & markup stripping (`<br>`, escaped newlines, `"Dear ..."` greetings, sign-offs); lowercase; no stemming.
  - Deduplication on cleaned body and short-text filtering (`body >= 5` words, `answer >= 10` words) **before** splitting out 300 stratified held-out queries (`14,399` KB tickets + `300` held-out HF queries).
  - Imputation (`subject` fallback from body, `version` median + flag, priority-grouped `resolution_hours` median + `is_open`), encoding (ordinal, one-hot, label, multi-hot), and `log1p` + z-score scaling **fit strictly on the KB split**.

### 2. Feature Engineering & Importance
Five domain features were built from the cleaned tickets:
1. **Issue category keyword scores** (8 normalized IT domains: access, network/VPN, email, printers, hardware, crashes/errors, performance, security).
2. **Device/OS mention flag** (binary).
3. **Urgency score (0 to 1)** from weighted ITIL urgency terms (`down`, `outage`, `all users`, `ASAP`) + exclamation marks.
4. **Log body word count** (`log1p`).
5. **Scaled ticket age** (derived from the random synthetic SLA timestamps—included deliberately as a negative control).

A `LogisticRegression` queue router trained on an 80/20 stratified KB split was evaluated with 10-repeat `permutation_importance` (macro-F1).

### 3. Retrieval Architecture & Interface
- **Baseline:** `TfidfVectorizer` (unigrams + bigrams, English stop words removed, `min_df=2`, sublinear TF) on cleaned subject + body.
- **Semantic Retriever:** `all-MiniLM-L6-v2` (384-d) using **field-combined embeddings** (`normalize(E_subject + E_body)`), which outperformed single-string concatenation by preventing long bodies from drowning out short subjects.
- **Fixed Re-Rank:** Top-20 hits re-ranked via `0.9 * cosine_similarity + 0.1 * keyword_vector_cosine` (weight fixed upfront, never tuned on test queries).
- **Interface:** Interactive `ipywidgets` UI (with `input()` fallback) plus redacted feedback logging (`1 / 2 / 3 / none`).

---

## Results & Evaluation

All numbers below come from the verified Google Colab T4 GPU run ([open notebook](https://colab.research.google.com/drive/1w2-ib4tKsI4RKU6HpPy84M_2Qutf6mIY?usp=sharing)).

### Data Quality, Redaction & Feature Checks
- **PII Redaction Audit:** **60 / 60 (100%)** injected emails, IPv4s, phones, and MACs masked; **0 / 200 (0.0%)** false positives on clean technical sentences (version strings like `v10.0.19045.3803` left untouched).
- **Feature Validation:** Urgency score correlated significantly with ticket priority (Spearman $\rho = 0.1284, p = 5.93 \times 10^{-54}$) and ranked **#1** in router permutation importance. Synthetic `ticket_age_scaled` ranked **#14 / 17** ($\approx 0$), confirming the importance test did not invent noise signal. Queue router accuracy hit **0.464**, beating the **0.457** majority-queue floor.

![Feature Importance](results/fig3_feature_importance.png)

### Retrieval Benchmarks (Strict Relevance Rule: Same Queue + Same `tag_1` + Tag Jaccard $\ge 0.5$)

| Method | 300 Held-Out HF Queries: R@1 | R@5 | MRR@10 | Top-1 Queue | 30 Low-Overlap Tier 1 Queries: R@1 | R@3 | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random baseline | 0.010 | 0.083 | 0.043 | 0.323 (floor 0.457) | — | — | — |
| TF-IDF (cleaned) | 0.337 | 0.553 | 0.427 | 0.653 | 0.733 | 0.900 | 0.809 |
| MiniLM (`E_subj + E_body`) | 0.357 | **0.563** | **0.448** | 0.673 | **0.933** | **1.000** | **0.961** |
| MiniLM + 0.9/0.1 Re-rank | **0.357** | 0.563 | 0.447 | **0.683** | 0.900 | 1.000 | 0.944 |

- **Honest statistical check (1,000 paired bootstraps on 300 HF queries):** MiniLM improved over cleaned TF-IDF by `+0.010` R@5 (`95% CI [-0.043, +0.063]`) and `+0.021` MRR@10 (`95% CI [-0.021, +0.065]`)—a positive gain, though not statistically separated from zero at $N=300$ because boilerplate-cleaned HF tickets share heavy keyword overlap.
- **Where embeddings decisively win:** On the **30 hand-written Tier 1 queries** (written independently with low lexical overlap, mean max Jaccard `0.109`), MiniLM jumped **+0.200 on Recall@1 (`0.933` vs. `0.733`)** and **+0.152 on MRR@10 (`0.961` vs. `0.809`)**, returning a **Helpful** top-3 fix on **24 / 30 (80%)** queries.
- **Runtime & Efficiency:** `11.98 ms` per query on Colab T4 (`17.16 ms` on CPU, well under the 1 s target); peak RAM **2.77 GB**.

![Retrieval Comparison](results/fig5_retrieval_comparison.png)

![Hand-Written Query Evaluation and Error Analysis](results/fig6_handwritten_and_errors.png)

---

## Learning Outcomes

- **Boilerplate hides semantic signal:** Stripping `"Dear Customer Support"` greetings and `<br>` tags plus encoding subject and body separately made MiniLM overtake TF-IDF on both query sets.
- **Test for lexical-overlap bias:** Checking Jaccard overlap (`0.109`) between the 30 hand-written evaluation queries and the 60 supplement tickets gave an honest test of semantic search instead of inflated exact-word matching.
- **Include a negative-control feature:** Watching synthetic random `ticket_age_scaled` land near zero in permutation importance verified the evaluation pipeline wasn't overfitting.
- **Guard regexes against domain strings:** Unanchored IPv4 regexes corrupted software version numbers in 5% of clean technical sentences; adding lookbehind/lookahead guards dropped false positives to `0 / 200` while keeping `60 / 60` real PII redactions.

## Post-Submission Critique & V2 Refinements

After reviewing the completed prototype and instructor feedback, three preprocessing and tuning choices stand out for the next iteration (kept documented here rather than silently altered so the numbers above stay matched to the verified Colab run):

1. **Stop median-imputing `version`:** Roughly 42% of `version` values were missing, and filling them with a median (`400`) invents a version number no real ticket ever had. V2 will keep only the `version_missing` indicator flag and drop the imputed numeric value.
2. **Drop the synthetic SLA timing layer:** Generating synthetic timestamps and resolution hours only to impute gaps and scale them adds cleanup work for invented fields that retrieval never uses. Dropping those columns and stating why is cleaner.
3. **Tune the re-rank weight on a validation split:** Fixing `0.9 / 0.1` upfront avoided test leakage, but the fixed 0.1 keyword weight slightly hurt MiniLM recall on the Tier 1 queries (`0.933 -> 0.900`). Tuning the blend weight on a separate validation split lets the data decide whether re-ranking helps or should be set to `0`.

---

## How to Run

### Option 1 — Google Colab (Recommended)
Open [HelpDesk_Assistant_Devin_Whaley_ITAI2377.ipynb](https://colab.research.google.com/drive/1w2-ib4tKsI4RKU6HpPy84M_2Qutf6mIY?usp=sharing), select **Runtime → Change runtime type → T4 GPU** (CPU also works), and click **Runtime → Run all**.

### Option 2 — Local Python Pipeline
```bash
pip install -r requirements.txt
python run_pipeline.py
```

See [data/README.md](data/README.md) for dataset licensing and schema details.
