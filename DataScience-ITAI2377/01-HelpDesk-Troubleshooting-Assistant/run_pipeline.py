"""
ITAI 2377 Final Project — Full End-to-End Pipeline Runner (v2, refined cleaning & redaction)
Devin Whaley | Houston City College | December 2, 2026
Runs W1 -> W4 with seed=42, saves all verified metrics, charts, and demo outputs.
"""

import json
import os
import re
import time
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import psutil
import torch
from scipy.stats import spearmanr, skew
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer, StandardScaler

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATION (matches starter notebook)
# ==============================================================================
SEED = 42
TOP_K = 3
RERANK_TOP_N = 20
RERANK_ALPHA = 0.9   # 0.9 * retriever similarity + 0.1 * keyword cosine (fixed in midterm plan)
RERANK_BETA = 0.1

BASE_DIR = Path(r"C:\Users\swirl\.gemini\antigravity\scratch\itai2377-final")
CACHE_DIR = BASE_DIR / "cache"
FIG_DIR = BASE_DIR / "figures"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)
STATS = {}

# Visual palette matching the starter notebook
BLUE = "#4C72B0"
ORANGE = "#DD8452"
GREEN = "#55A868"
RED = "#C44E52"
GRAY = "#7F7F7F"
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})


# ==============================================================================
# W1: DATA COLLECTION & PREPROCESSING
# ==============================================================================
print("=" * 72)
print("W1: DATA COLLECTION & PREPROCESSING")
print("=" * 72)

t_start = time.time()
raw_parquet = CACHE_DIR / "raw_tickets.parquet"
raw = pd.read_parquet(raw_parquet)
STATS["raw_rows"], STATS["raw_cols"] = int(raw.shape[0]), int(raw.shape[1])
print(f"Loaded raw tickets: {raw.shape}")

# Step 2: Scope to English + 4 IT queues (exact starter notebook logic)
en = raw[raw["language"] == "en"].copy()
IT_KEYWORDS = ["technical", "it support", "product support", "outage", "maintenance"]
queues = en["queue"].dropna().unique()
it_queues = sorted(q for q in queues if any(k in q.lower() for k in IT_KEYWORDS))
scoped = en[en["queue"].isin(it_queues)].copy().reset_index(drop=True)
scoped["source"] = "hf"
STATS["en_rows"] = int(len(en))
STATS["it_queues"] = it_queues
STATS["scoped_rows"] = int(len(scoped))
print(f"Step 2 (Scope): {len(raw):,} -> {len(scoped):,} rows across {len(it_queues)} IT queues")

# Step 3: Load 60 hand-written Tier 1 supplement tickets
with open(BASE_DIR / "tier1_supplement_60.json", "r", encoding="utf-8") as f:
    supp_records = json.load(f)
supp_df = pd.DataFrame(supp_records)
assert len(supp_df) == 60, f"Expected 60 supplement rows, got {len(supp_df)}"
STATS["supplement_rows"] = int(len(supp_df))
print(f"Step 3 (Tier 1 Supplement): loaded {len(supp_df)} synthetic_kb rows")

# Step 4: Synthetic SLA timing layer (seed 42 — exact starter notebook generator)
SLA_MEDIAN_H = {
    "critical": 4, "urgent": 4, "high": 8,
    "medium": 24, "normal": 24, "low": 72, "very_low": 120
}
def median_hours(p):
    return SLA_MEDIAN_H.get(str(p).strip().lower().replace(" ", "_"), 24)

def add_synthetic_sla(df, rng_obj, start_date="2025-01-01"):
    df = df.copy()
    n = len(df)
    start = pd.Timestamp(start_date)
    df["created_at"] = start + pd.to_timedelta(rng_obj.uniform(0, 547, n), unit="D")
    df["resolution_hours"] = np.round(
        rng_obj.lognormal(mean=np.log([median_hours(p) for p in df["priority"]]), sigma=0.6), 2
    )
    open_mask = rng_obj.random(n) < 0.04
    df.loc[open_mask, "resolution_hours"] = np.nan
    snapshot = start + pd.Timedelta(days=548)
    df["ticket_age_days"] = ((snapshot - df["created_at"]).dt.total_seconds() / 86400).round(1)
    return df, float(open_mask.mean() * 100)

scoped, open_pct_hf = add_synthetic_sla(scoped, rng)
supp_df, open_pct_supp = add_synthetic_sla(supp_df, rng)
STATS["synthetic_open_pct_hf"] = round(open_pct_hf, 2)
STATS["sla_medians_before"] = scoped.groupby("priority")["resolution_hours"].median().round(2).to_dict()
print(f"Step 4 (Synthetic SLA): open % = {open_pct_hf:.2f}%, medians = {STATS['sla_medians_before']}")

# Audit helpers (before & after)
RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
RE_MAC = re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")
RE_IPV4 = re.compile(
    r"(?<![A-Za-z0-9_.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![A-Za-z0-9_.])"
)
# Phone numbers: catches US/intl formats, +10-digit strings, and broken-paren dataset strings like "+123) 456-7890"
# while never matching numeric ranges like "4500-9000" or version/build IDs.
RE_PHONE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[\s.)-]+(?:\(?\d{2,4}\)?[\s.-]+)?\d{3,4}[\s.-]\d{4}"
    r"|\+\d{10,13}\b"
    r"|\(\d{3}\)[\s.-]?\d{3}[\s.-]\d{4}"
    r"|\b1-\d{3}-\d{3}-\d{4}\b"
    r"|\b\d{3}[\s.-]\d{3}[\s.-]\d{4}\b"
    r"|\b00\d{2}[\s.-]?\d{2,4}[\s.-]?\d{5,9}\b"
    r")(?!\w)"
)
STARTER_PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d")
PLACEHOLDER_RE = re.compile(r"<[^<>]{2,30}>")
MARKUP_RE = re.compile(r"<br\s*/?>|&nbsp;|\\n", re.IGNORECASE)
VERSION_PREFIX_RE = re.compile(r"(?:driver|version|ver\.?|build|firmware|release|client|patch|v)\s*$", re.IGNORECASE)

def audit_text_series(df, cols=("subject", "body", "answer")):
    joined = df[cols[0]].fillna("").astype(str)
    for c in cols[1:]:
        joined = joined + " " + df[c].fillna("").astype(str)
    pii_strict = {
        "email": int(joined.str.contains(RE_EMAIL, regex=True).sum()),
        "ipv4": int(joined.str.contains(RE_IPV4, regex=True).sum()),
        "mac": int(joined.str.contains(RE_MAC, regex=True).sum()),
        "phone": int(joined.str.contains(RE_PHONE, regex=True).sum()),
    }
    phone_starter = int(joined.str.contains(STARTER_PHONE_RE, regex=True).sum())
    slots = joined.str.findall(PLACEHOLDER_RE).explode().dropna().str.lower().value_counts()
    markup = int(joined.str.contains(MARKUP_RE, regex=True).sum())
    body_l = df[cols[1]].fillna("").astype(str).str.lower()
    dear_pct = round(float(body_l.str.strip().str.startswith("dear").mean() * 100), 2)
    cs_pct = round(float(body_l.str.contains("customer support", regex=False).mean() * 100), 2)
    signoff_pct = round(float(df[cols[2]].fillna("").astype(str).str.lower().str.contains(
        r"best regards|kind regards|sincerely|warm regards", regex=True).mean() * 100), 2)
    return {
        "pii_strict": pii_strict,
        "phone_starter_hits": phone_starter,
        "placeholder_rows": int(joined.str.contains(PLACEHOLDER_RE, regex=True).sum()),
        "unique_placeholder_slots": int(len(slots)),
        "markup_rows": markup,
        "starts_with_dear_pct": dear_pct,
        "mentions_customer_support_pct": cs_pct,
        "answer_signoff_pct": signoff_pct,
    }

before_audit = audit_text_series(scoped)
STATS["audit_before"] = before_audit
print("Before cleaning audit:", json.dumps(before_audit, indent=2))

USED_FIELDS = ["subject", "body", "answer", "type", "queue", "priority", "version", "tag_1", "resolution_hours", "ticket_age_days"]
def calc_missing_pct(df, cols):
    out = {}
    for c in cols:
        if df[c].dtype == object:
            miss = df[c].isna() | (df[c].astype(str).str.strip() == "")
        else:
            miss = df[c].isna()
        out[c] = round(float(miss.mean() * 100), 2)
    return out

STATS["missing_before_used"] = calc_missing_pct(scoped, USED_FIELDS)
STATS["dup_body_before"] = int(scoped.duplicated(subset=["body"]).sum())
raw_body_words_arr = scoped["body"].fillna("").astype(str).str.split().str.len().to_numpy()
raw_res_hours_arr = scoped["resolution_hours"].dropna().to_numpy()
STATS["skew_before"] = {
    "body_words": round(float(skew(raw_body_words_arr)), 3),
    "resolution_hours": round(float(skew(raw_res_hours_arr)), 3),
}

# Step 5: PII Redaction (shared by KB and online queries)
SLOT_MAP = {
    "<name>": "[NAME]", "<user>": "[NAME]", "<username>": "[NAME]", "<company>": "[NAME]",
    "<tel_num>": "[PHONE]", "<phone>": "[PHONE]", "<phone_number>": "[PHONE]",
    "<acc_num>": "[ACCOUNT]", "<account>": "[ACCOUNT]", "<ref_num>": "[ACCOUNT]", "<order_num>": "[ACCOUNT]",
    "<email>": "[EMAIL]", "<email_address>": "[EMAIL]",
    "<ip>": "[IP]", "<ip_address>": "[IP]",
    "<mac>": "[MAC]", "<mac_address>": "[MAC]",
}
RE_HTML_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
RE_OTHER_SLOT = re.compile(r"<(?!br\b)([a-zA-Z][a-zA-Z0-9_\- ]{1,28})>")

def _replace_ipv4_unless_version(match):
    prefix = match.string[max(0, match.start() - 16):match.start()]
    if VERSION_PREFIX_RE.search(prefix):
        return match.group(0)
    return "[IP]"

def redact_pii(text: str) -> str:
    if not isinstance(text, str) or not text:
        return ""
    s = text
    # 1. Normalize template slots (leaving <br> for markup cleanup in Step 6)
    s = RE_OTHER_SLOT.sub(lambda m: SLOT_MAP.get(m.group(0).lower().strip(), "[REDACTED]"), s)
    # 2. Mask literal emails, MACs, IPv4s (skipping driver/version strings), and phone numbers
    s = RE_EMAIL.sub("[EMAIL]", s)
    s = RE_MAC.sub("[MAC]", s)
    s = RE_IPV4.sub(_replace_ipv4_unless_version, s)
    s = RE_PHONE.sub("[PHONE]", s)
    return s

# Step 6: Text Cleaning (shared by KB and online queries)
RE_ESCAPED_NL = re.compile(r"(?:\\r\\n|\\n|\\r|\r\n|\n|\r)+")
RE_HTML_ENT = re.compile(r"&nbsp;|&amp;|&lt;|&gt;", re.IGNORECASE)
RE_GREETING = re.compile(
    r"^\s*(?:"
    r"dear\s+[^,.!?\n]{1,40}[,!:]?\s*"
    r"|(?:hello|hi|hey|greetings|good\s+(?:morning|afternoon|evening))\s+"
    r"(?:customer\s+support(?:\s+team)?|support(?:\s+team)?|technical\s+support(?:\s+team)?|"
    r"it\s+support(?:\s+team)?|help\s*desk(?:\s+team)?|team|all|\[name\]|sir(?:\s*/\s*madam)?)[,!:\s]*"
    r"|(?:customer\s+support(?:\s+team)?|support\s+team|technical\s+support(?:\s+team)?)\s*[,!:]\s*"
    r"|to\s+whom\s+it\s+may\s+concern[,!:\s]*"
    r")",
    re.IGNORECASE,
)
RE_OPENER = re.compile(
    r"^\s*(?:"
    r"i\s+hope\s+this\s+(?:message|email)\s+(?:finds|reaches)\s+you\s+well\.?\s*"
    r"|thank\s+you\s+for\s+(?:reaching\s+out|contacting\s+us|your\s+inquiry)(?:[\s,]+\[name\])?\.?\s*"
    r"|i\s+am\s+(?:writing|reaching\s+out|contacting\s+you)\s+to\s+(?:report|request|inquire\s+about|seek)\s+"
    r")",
    re.IGNORECASE,
)
RE_SIGNOFF = re.compile(
    r"(?:\b(?:best\s+regards|kind\s+regards|warm\s+regards|regards|sincerely|cheers|"
    r"thank\s+you\s+in\s+advance|thanks\s+in\s+advance|many\s+thanks|thanks\s+and\s+regards)\b"
    r".{0,60}$)",
    re.IGNORECASE,
)
RE_TOKENS_FOR_INDEX = re.compile(r"\[(?:name|phone|account|email|ip|mac|redacted)\]", re.IGNORECASE)
RE_MULTI_SPACE = re.compile(r"\s+")

def clean_text(text: str, strip_boilerplate: bool = True, strip_tokens: bool = False) -> str:
    if not isinstance(text, str) or not text:
        return ""
    s = RE_HTML_BR.sub(" ", text)
    s = RE_ESCAPED_NL.sub(" ", s)
    s = RE_HTML_ENT.sub(" ", s)
    s = RE_MULTI_SPACE.sub(" ", s).strip()
    if strip_boilerplate:
        for _ in range(3):
            prev = s
            s = RE_GREETING.sub("", s).strip()
            s = RE_OPENER.sub("", s).strip()
            if s == prev:
                break
        s = RE_SIGNOFF.sub("", s).strip()
    if strip_tokens:
        s = RE_TOKENS_FOR_INDEX.sub(" ", s)
    s = s.lower()
    s = RE_MULTI_SPACE.sub(" ", s).strip()
    return s

# Apply Steps 5 & 6 to scoped HF rows and 60 supplement rows
for df in (scoped, supp_df):
    for col in ["subject", "body", "answer"]:
        df[f"{col}_redacted"] = df[col].fillna("").astype(str).map(redact_pii)
    df["subject_clean"] = df["subject_redacted"].map(lambda x: clean_text(x, strip_boilerplate=True, strip_tokens=False))
    df["body_clean"] = df["body_redacted"].map(lambda x: clean_text(x, strip_boilerplate=True, strip_tokens=False))
    df["answer_clean"] = df["answer_redacted"].map(lambda x: clean_text(x, strip_boilerplate=True, strip_tokens=False))
    # Search-index versions strip placeholder tokens ([name]/[phone]/[account]) so boilerplate tokens don't dilute embeddings
    df["subject_idx"] = df["subject_redacted"].map(lambda x: clean_text(x, strip_boilerplate=True, strip_tokens=True))
    df["body_idx"] = df["body_redacted"].map(lambda x: clean_text(x, strip_boilerplate=True, strip_tokens=True))
    # Human-readable redacted display answer (clean whitespace/markup, keep natural casing and [TOKEN] markers)
    df["answer_display"] = df["answer_redacted"].map(
        lambda x: RE_MULTI_SPACE.sub(" ", RE_HTML_ENT.sub(" ", RE_ESCAPED_NL.sub(" ", RE_HTML_BR.sub(" ", x)))).strip()
    )

after_audit = audit_text_series(scoped, cols=("subject_clean", "body_clean", "answer_clean"))
joined_red = scoped["subject_redacted"] + " " + scoped["body_redacted"] + " " + scoped["answer_redacted"]
after_audit["canonical_tokens_counts"] = joined_red.str.findall(r"\[[A-Z]+\]").explode().value_counts().to_dict()
STATS["audit_after"] = after_audit
print("After cleaning audit:", json.dumps(after_audit, indent=2))

# Step 7: Drop unusable rows (empty, body < 5 words, answer < 10 words, duplicate cleaned bodies)
tag_cols = [f"tag_{i}" for i in range(1, 9)]
def extract_tags(df):
    return df[tag_cols].apply(
        lambda r: {str(t).strip().lower() for t in r if pd.notna(t) and str(t).strip()}, axis=1
    )

scoped["tags"] = extract_tags(scoped)
supp_df["tags"] = extract_tags(supp_df)

n_before_drop = len(scoped)
scoped["body_words_clean"] = scoped["body_clean"].str.split().str.len()
scoped["answer_words_clean"] = scoped["answer_clean"].str.split().str.len()
supp_df["body_words_clean"] = supp_df["body_clean"].str.split().str.len()
supp_df["answer_words_clean"] = supp_df["answer_clean"].str.split().str.len()

short_body_mask = scoped["body_words_clean"] < 5
short_ans_mask = scoped["answer_words_clean"] < 10
no_tag_mask = scoped["tags"].str.len() == 0

kb_hf_all = scoped[~short_body_mask & ~short_ans_mask & ~no_tag_mask].copy()
n_after_len = len(kb_hf_all)
kb_hf_all = kb_hf_all.drop_duplicates(subset=["body_clean"]).reset_index(drop=True)
n_after_dedup = len(kb_hf_all)

STATS["drop_summary"] = {
    "before_drop": int(n_before_drop),
    "dropped_short_body_lt5": int(short_body_mask.sum()),
    "dropped_short_answer_lt10": int(short_ans_mask.sum()),
    "dropped_no_tags": int(no_tag_mask.sum()),
    "after_length_filter": int(n_after_len),
    "dropped_duplicates_clean": int(n_after_len - n_after_dedup),
    "usable_hf_rows": int(n_after_dedup),
}
print("Step 7 (Drop rows):", STATS["drop_summary"])

# Step 8: Stratified split BEFORE fitting anything (300 held-out HF queries)
counts = kb_hf_all["queue"].value_counts()
kb_hf_all = kb_hf_all[kb_hf_all["queue"].isin(counts[counts >= 10].index)].reset_index(drop=True)
kb_hf, test_hf = train_test_split(kb_hf_all, test_size=300, stratify=kb_hf_all["queue"], random_state=SEED)
kb_hf = kb_hf.reset_index(drop=True)
test_hf = test_hf.reset_index(drop=True)

# Append 60 synthetic_kb rows ONLY to KB
kb = pd.concat([kb_hf, supp_df], ignore_index=True)
kb["ticket_id"] = np.arange(1, len(kb) + 1)
test_hf["ticket_id"] = np.arange(100001, 100001 + len(test_hf))

def make_query_col(df, subj_col, body_col):
    def _fn(row):
        subj = str(row[subj_col]).strip() if pd.notna(row[subj_col]) else ""
        if len(subj.split()) >= 4:
            return subj
        return " ".join(str(row[body_col]).split()[:30])
    return df.apply(_fn, axis=1)

test_hf["query_raw"] = make_query_col(test_hf, "subject", "body")
test_hf["query_clean"] = make_query_col(test_hf, "subject_idx", "body_idx")

assert len(set(kb["body_clean"]) & set(test_hf["body_clean"])) == 0, "LEAKAGE detected!"
assert (test_hf["source"] == "hf").all(), "Synthetic ticket leaked into test_hf!"
assert int((kb["source"] == "synthetic_kb").sum()) == 60
STATS["kb_hf_rows"] = int(len(kb_hf))
STATS["kb_total_rows"] = int(len(kb))
STATS["test_hf_rows"] = int(len(test_hf))
print(f"Step 8 (Split): KB = {len(kb_hf):,} HF + 60 synthetic_kb = {len(kb):,} | Test HF = {len(test_hf)}")

# Step 9: Missing value imputation (FIT ON KB ONLY!)
def first_sentence_or_words(text, max_words=10):
    if not isinstance(text, str) or not text.strip():
        return "general support inquiry"
    sent = re.split(r"[.!?]+", text.strip())[0].strip()
    words = sent.split()
    return " ".join(words[:max_words]) if words else "general support inquiry"

kb_version_median = float(kb["version"].median())
kb_res_medians_by_prio = kb.groupby("priority")["resolution_hours"].median().to_dict()
kb_res_global_median = float(kb["resolution_hours"].median())

def impute_from_kb_stats(df):
    df = df.copy()
    subj_miss = df["subject_clean"].isna() | (df["subject_clean"].str.strip() == "")
    df["subject_missing_flag"] = subj_miss.astype(int)
    df.loc[subj_miss, "subject_clean"] = df.loc[subj_miss, "body_clean"].map(first_sentence_or_words)
    df.loc[subj_miss, "subject_idx"] = df.loc[subj_miss, "body_idx"].map(first_sentence_or_words)

    subj_disp_miss = df["subject_redacted"].isna() | (df["subject_redacted"].str.strip() == "")
    df.loc[subj_disp_miss, "subject_redacted"] = df.loc[subj_disp_miss, "body_redacted"].map(first_sentence_or_words)

    ver_miss = df["version"].isna()
    df["version_missing_flag"] = ver_miss.astype(int)
    df["version_imputed"] = df["version"].fillna(kb_version_median)

    open_miss = df["resolution_hours"].isna()
    df["is_open"] = open_miss.astype(int)
    df["resolution_hours_imputed"] = df.apply(
        lambda r: kb_res_medians_by_prio.get(r["priority"], kb_res_global_median)
        if pd.isna(r["resolution_hours"]) else float(r["resolution_hours"]),
        axis=1,
    )
    return df

kb = impute_from_kb_stats(kb)
test_hf = impute_from_kb_stats(test_hf)

USED_AFTER = [
    "subject_clean", "body_clean", "answer_clean", "type", "queue",
    "priority", "version_imputed", "tag_1", "resolution_hours_imputed", "ticket_age_days"
]
STATS["missing_after_used"] = calc_missing_pct(kb, USED_AFTER)
assert all(v == 0.0 for v in STATS["missing_after_used"].values())
STATS["kb_imputation_params"] = {
    "version_median": kb_version_median,
    "resolution_median_by_priority": {k: round(float(v), 2) for k, v in kb_res_medians_by_prio.items()},
}
print("Step 9 (Imputation): 0.0% missing across all 10 used columns (fit on KB only)")

# Step 10: Encode categoricals & scale numerics (FIT ON KB ONLY!)
PRIORITY_MAP = {"low": 0, "medium": 1, "high": 2}
kb["priority_ord"] = kb["priority"].str.lower().map(PRIORITY_MAP).astype(int)
test_hf["priority_ord"] = test_hf["priority"].str.lower().map(PRIORITY_MAP).astype(int)

queue_le = LabelEncoder().fit(kb["queue"])
kb["queue_id"] = queue_le.transform(kb["queue"])
test_hf["queue_id"] = queue_le.transform(test_hf["queue"])

TYPE_CATS = sorted(kb["type"].unique().tolist())
for t in TYPE_CATS:
    col = f"type_{t.lower()}"
    kb[col] = (kb["type"] == t).astype(int)
    test_hf[col] = (test_hf["type"] == t).astype(int)

mlb_kb = MultiLabelBinarizer(sparse_output=True).fit(kb["tags"])
STATS["unique_tags_kb"] = int(len(mlb_kb.classes_))

kb["log_text_len"] = np.log1p(kb["body_words_clean"].astype(float))
test_hf["log_text_len"] = np.log1p(test_hf["body_words_clean"].astype(float))
kb["log_resolution_hours"] = np.log1p(kb["resolution_hours_imputed"].astype(float))
test_hf["log_resolution_hours"] = np.log1p(test_hf["resolution_hours_imputed"].astype(float))

SCALE_COLS = ["log_text_len", "log_resolution_hours", "ticket_age_days", "version_imputed"]
scaler = StandardScaler().fit(kb[SCALE_COLS])
kb_scaled = scaler.transform(kb[SCALE_COLS])
test_scaled = scaler.transform(test_hf[SCALE_COLS])

SCALED_NAMES = ["log_text_len_scaled", "resolution_hours_scaled", "ticket_age_scaled", "version_scaled"]
for i, name in enumerate(SCALED_NAMES):
    kb[name] = kb_scaled[:, i]
    test_hf[name] = test_scaled[:, i]

STATS["skew_after"] = {
    "body_words_log_scaled": round(float(skew(kb["log_text_len_scaled"])), 3),
    "resolution_hours_log_scaled": round(float(skew(kb["resolution_hours_scaled"])), 3),
}
STATS["scaled_check"] = {
    name: {"mean": round(float(kb[name].mean()), 4), "std": round(float(kb[name].std(ddof=0)), 4)}
    for name in SCALED_NAMES
}
assert abs(kb["resolution_hours_scaled"].mean()) < 1e-6 and abs(kb["resolution_hours_scaled"].std(ddof=0) - 1.0) < 1e-6
print("Step 10 (Encode & Scale): skew before/after =", STATS["skew_before"], "->", STATS["skew_after"])

# Save processed KB checkpoint and 10-row sample
kb_export_cols = [
    "ticket_id", "source", "queue", "queue_id", "type", "priority", "priority_ord",
    "subject_clean", "body_words_clean", "log_text_len_scaled",
    "resolution_hours_imputed", "resolution_hours_scaled", "is_open",
    "version_imputed", "version_missing_flag", "ticket_age_days", "ticket_age_scaled"
]
kb.drop(columns=["tags"]).to_parquet(OUT_DIR / "kb_processed.parquet", index=False)
sample_10 = pd.concat([kb[kb["source"] == "hf"].head(7), kb[kb["source"] == "synthetic_kb"].head(3)], ignore_index=True)
sample_10[kb_export_cols].to_csv(OUT_DIR / "sample_10_processed.csv", index=False)

# --- W1 Figure 1: Before/After Distributions ---
fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.2))
axes[0, 0].hist(raw_body_words_arr, bins=45, color=ORANGE, alpha=0.85, edgecolor="white", linewidth=0.3)
axes[0, 0].set_title(f"Before: Raw body word count (skew = {STATS['skew_before']['body_words']})")
axes[0, 0].set_xlabel("Words")
axes[0, 0].set_ylabel("Tickets")

axes[0, 1].hist(kb["log_text_len_scaled"], bins=45, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.3)
axes[0, 1].set_title(f"After: log1p + z-score body length (skew = {STATS['skew_after']['body_words_log_scaled']})")
axes[0, 1].set_xlabel("Standardized value (mean = 0.0, SD = 1.0)")
axes[0, 1].set_ylabel("Tickets")

axes[1, 0].hist(np.clip(raw_res_hours_arr, 0, 250), bins=45, color=ORANGE, alpha=0.85, edgecolor="white", linewidth=0.3)
axes[1, 0].set_title(f"Before: Resolution hours [synthetic] (skew = {STATS['skew_before']['resolution_hours']})")
axes[1, 0].set_xlabel("Hours (clipped at 250 for view)")
axes[1, 0].set_ylabel("Tickets")

axes[1, 1].hist(kb["resolution_hours_scaled"], bins=45, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.3)
axes[1, 1].set_title(f"After: log1p + z-score resolution [synthetic] (skew = {STATS['skew_after']['resolution_hours_log_scaled']})")
axes[1, 1].set_xlabel("Standardized value (mean = 0.0, SD = 1.0)")
axes[1, 1].set_ylabel("Tickets")

plt.suptitle("Distribution Comparison Before and After Preprocessing (W1)", fontsize=12, fontweight="bold", y=0.99)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_before_after_distributions.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# --- W1 Figure 2: Missing Values & Data Quality Before vs After ---
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
miss_cols = ["version", "subject", "resolution_hours", "answer", "body"]
miss_labels = ["version", "subject", "resolution_hours\n(synthetic)", "answer", "body"]
before_vals = [STATS["missing_before_used"][c] for c in miss_cols]
after_vals = [0.0] * len(miss_cols)
x = np.arange(len(miss_cols))
w = 0.36
axes[0].bar(x - w/2, before_vals, width=w, color=ORANGE, label="Before imputation")
axes[0].bar(x + w/2, after_vals, width=w, color=BLUE, label="After imputation")
for i, v in enumerate(before_vals):
    axes[0].text(i - w/2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
    axes[0].text(i + w/2, 0.8, "0.0%", ha="center", va="bottom", fontsize=8.5, color=BLUE)
axes[0].set_xticks(x)
axes[0].set_xticklabels(miss_labels, fontsize=9)
axes[0].set_ylabel("Missing (%)")
axes[0].set_ylim(0, 50)
axes[0].set_title("A. Missing values in used columns")
axes[0].legend(fontsize=8.5)

q_labels = ["Duplicate\nbodies", "Starts with\n'Dear'", "Markup /\nescaped \\n", "Phone/PII\nhits"]
q_before = [
    STATS["dup_body_before"],
    int(round(STATS["audit_before"]["starts_with_dear_pct"] * len(scoped) / 100)),
    STATS["audit_before"]["markup_rows"],
    sum(STATS["audit_before"]["pii_strict"].values()),
]
q_after = [
    0,
    int(round(STATS["audit_after"]["starts_with_dear_pct"] * len(scoped) / 100)),
    STATS["audit_after"]["markup_rows"],
    sum(STATS["audit_after"]["pii_strict"].values()),
]
x2 = np.arange(len(q_labels))
axes[1].bar(x2 - w/2, q_before, width=w, color=ORANGE, label="Before cleaning")
axes[1].bar(x2 + w/2, q_after, width=w, color=BLUE, label="After cleaning")
for i, v in enumerate(q_before):
    axes[1].text(i - w/2, v + 55, f"{v:,}", ha="center", va="bottom", fontsize=8.5)
    axes[1].text(i + w/2, q_after[i] + 55, f"{q_after[i]}", ha="center", va="bottom", fontsize=8.5, color=BLUE)
axes[1].set_xticks(x2)
axes[1].set_xticklabels(q_labels, fontsize=9)
axes[1].set_ylabel("Affected rows")
axes[1].set_ylim(0, max(q_before) * 1.18)
axes[1].set_title("B. Text & PII defects removed")
axes[1].legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_quality_before_after.png", dpi=180, bbox_inches="tight")
plt.close(fig)


# ==============================================================================
# W2: FEATURE ENGINEERING & QUEUE ROUTER
# ==============================================================================
print("\n" + "=" * 72)
print("W2: FEATURE ENGINEERING & QUEUE ROUTER")
print("=" * 72)

# Feature 1: 8 domain-specific issue category keyword lists (length-normalized)
CATEGORY_KEYWORDS = {
    "kw_access": re.compile(r"\b(?:password|passphrase|login|log in|sign in|signin|account|lockout|locked|mfa|2fa|two-factor|authenticator|sso|saml|oauth|credential|credentials|keychain|permission|permissions|access|unlock|pin|bitlocker|totp|user)\b", re.I),
    "kw_network_vpn": re.compile(r"\b(?:vpn|wi-?fi|wireless|network|ethernet|dns|dhcp|gateway|tunnel|ipsec|ssid|bandwidth|firewall|proxy|packet|latency|disconnect|disconnected|connection|connectivity|intranet|lan|vlan|radius|802\.1x|roaming|hotspot|server|outage|downtime|maintenance)\b", re.I),
    "kw_email": re.compile(r"\b(?:outlook|email|e-mail|mail|mailbox|inbox|outbox|exchange|smtp|imap|calendar|attachment|attachments|dmarc|dkim|spf|autodiscover|ost|pst|bounce|bounced)\b", re.I),
    "kw_printer": re.compile(r"\b(?:printer|printing|print|spooler|copier|scanner|mfp|toner|paper|jam|duplex|pcl|postscript|fuser|laserjet|ricoh|xerox|zebra|badge|driver)\b", re.I),
    "kw_hardware": re.compile(r"\b(?:laptop|desktop|workstation|monitor|keyboard|mouse|dock|usb|battery|bios|firmware|hard drive|ssd|cpu|ram|memory|motherboard|gpu|webcam|headset|device|hardware|thinkpad|macbook|iphone|ipad|tablet|yubikey|handheld)\b", re.I),
    "kw_crash_error": re.compile(r"\b(?:crash|crashed|crashing|error|bug|freeze|freezes|frozen|hang|hangs|exception|failure|failed|failing|fatal|fault|corrupt|corrupted|broken|patch|update|version|500|404|blue screen|bsod|terminate|terminating|integration|software|product|feature)\b", re.I),
    "kw_performance": re.compile(r"\b(?:slow|sluggish|lag|lagging|performance|timeout|timing out|delay|delayed|bottleneck|overload|throughput|spike|high cpu|100 percent|degradation|unresponsive|loading|optimization|scalability|scalable)\b", re.I),
    "kw_security": re.compile(r"\b(?:security|breach|phishing|malware|virus|trojan|ransomware|antivirus|edr|unauthorized|suspicious|compromise|vulnerability|encryption|certificate|compliance|audit|attack|data breach|intrusion|medical|patient|hipaa|gdpr)\b", re.I),
}
KW_COLS = list(CATEGORY_KEYWORDS.keys())

# Feature 2: Device / OS entity flag (0/1)
DEVICE_OS_RE = re.compile(
    r"\b(?:windows|win10|win11|macos|macbook|mac\b|linux|ubuntu|ios|android|iphone|ipad|chromebook|"
    r"laptop|desktop|workstation|notebook|thinkpad|latitude|pc\b|monitor|printer|copier|scanner|"
    r"server|router|switch|firewall|tablet|smartphone|handset|phone|dock|device|devices|hardware)\b",
    re.I,
)

# Feature 3: Urgency score (0 to 1) — transparent 3-tier ITIL Impact x Urgency weights
# Set a priori from ITIL Impact x Urgency tiers (never tuned on test queries):
#   Tier 3 (+0.35): business-wide / outage / security compromise
#   Tier 2 (+0.20): explicit urgency or immediate work stoppage
#   Tier 1 (+0.10): elevated operational friction
#   Exclamation mark cue: +0.05 per '!', capped at +0.15
URGENCY_TIERS = [
    (0.35, re.compile(r"\b(?:outage|down|all users|whole team|company-wide|entire organization|production|critical|breach|data breach|ransomware|data loss|server error 500|completely unreachable|system-wide|major disruption|widespread|downtime)\b", re.I)),
    (0.20, re.compile(r"\b(?:urgent|urgently|asap|immediate|immediately|emergency|can'?t work|cannot work|can'?t log in|cannot log in|blocked|locked out|crash|crashed|crashes|phishing|unauthorized|disruption|severe|major|halted|failure|fatal)\b", re.I)),
    (0.10, re.compile(r"\b(?:important|soon|deadline|intermittent|repeatedly|stuck|unable|error|slow|freeze|freezes|drops|rejected|failing|failed|priority|high priority|disrupting|impacting)\b", re.I)),
]

def compute_keyword_vector(text: str) -> np.ndarray:
    words = max(len(text.split()), 1)
    return np.array([len(pat.findall(text)) / words for pat in CATEGORY_KEYWORDS.values()], dtype=np.float32)

def compute_device_flag(text: str) -> int:
    return int(bool(DEVICE_OS_RE.search(text)))

def compute_urgency_score(clean_txt: str, raw_txt: str = "") -> float:
    score = 0.0
    for weight, pat in URGENCY_TIERS:
        hits = len(pat.findall(clean_txt))
        if hits > 0:
            score += min(weight * (1.0 + 0.5 * (hits - 1)), weight * 2.0)
    excl = raw_txt.count("!") if raw_txt else clean_txt.count("!")
    score += min(excl * 0.05, 0.15)
    return round(float(min(score, 1.0)), 3)

def build_nondup_text(df, subj_col="subject_idx", body_col="body_idx"):
    """Concatenate subject + body without duplicating imputed subjects."""
    out = []
    for s, b, miss in zip(df[subj_col], df[body_col], df["subject_missing_flag"]):
        s = str(s).strip() if pd.notna(s) else ""
        b = str(b).strip() if pd.notna(b) else ""
        if miss == 1 or not s or b.startswith(s):
            out.append(b)
        else:
            out.append(f"{s}. {b}")
    return pd.Series(out, index=df.index)

kb["index_text"] = build_nondup_text(kb, "subject_idx", "body_idx")
test_hf["index_text"] = build_nondup_text(test_hf, "subject_idx", "body_idx")

def add_engineered_features(df, text_col="index_text"):
    df = df.copy()
    combined_raw = (df["subject"].fillna("") + " " + df["body"].fillna("")).str.strip()
    kw_mat = np.vstack([compute_keyword_vector(t) for t in df[text_col]])
    for i, col in enumerate(KW_COLS):
        df[col] = kw_mat[:, i]
    df["device_os_flag"] = [compute_device_flag(t) for t in df[text_col]]
    df["urgency_score"] = [compute_urgency_score(c, r) for c, r in zip(df[text_col], combined_raw)]
    return df, kw_mat

kb, KB_KW_MAT = add_engineered_features(kb, "index_text")
# For test queries, compute keyword features strictly from test query_clean (what the assistant receives at query time!)
TEST_Q_KW_MAT = np.vstack([compute_keyword_vector(t) for t in test_hf["query_clean"]])
test_hf, _ = add_engineered_features(test_hf, "index_text")

# Feature validation checks
rho_urg, p_urg = spearmanr(kb["urgency_score"], kb["priority_ord"])
urg_by_prio = kb.groupby("priority")["urgency_score"].agg(["mean", "median"]).round(3).to_dict()
STATS["urgency_spearman"] = {"rho": round(float(rho_urg), 4), "p_value": float(p_urg), "by_priority": urg_by_prio}
print(f"Urgency vs. priority Spearman rho = {rho_urg:.4f} (p = {p_urg:.2e})")
print("Urgency mean by priority:", urg_by_prio["mean"])

# Supplement keyword alignment check
supp_kb = kb[kb["source"] == "synthetic_kb"].copy()
expected_kw_map = [
    ("password", "kw_access", 0, 10),
    ("mfa", "kw_access", 10, 20),
    ("vpn", "kw_network_vpn", 20, 30),
    ("printer", "kw_printer", 30, 40),
    ("outlook", "kw_email", 40, 50),
    ("wifi", "kw_network_vpn", 50, 60),
]
kw_supp_hits = {}
for cat, expected_col, lo, hi in expected_kw_map:
    sub = supp_kb.iloc[lo:hi]
    top_cols = sub[KW_COLS].idxmax(axis=1)
    kw_supp_hits[cat] = int((top_cols == expected_col).sum())
STATS["supplement_keyword_alignment"] = kw_supp_hits
print("Supplement keyword alignment (out of 10 each):", kw_supp_hits)

spot_20 = kb.sample(20, random_state=SEED)[["ticket_id", "subject_clean", "device_os_flag"]]
STATS["device_os_rate_kb"] = round(float(kb["device_os_flag"].mean() * 100), 2)
spot_20.to_csv(OUT_DIR / "device_flag_spotcheck_20.csv", index=False)

# Logistic Regression Queue Router (80/20 stratified on KB)
TYPE_OHE_COLS = [f"type_{t.lower()}" for t in TYPE_CATS]
ROUTER_FEATURES = KW_COLS + ["device_os_flag", "urgency_score", "log_text_len_scaled", "ticket_age_scaled", "priority_ord"] + TYPE_OHE_COLS
FEATURE_LABELS = {
    "kw_access": "KW: Access / Auth",
    "kw_network_vpn": "KW: Network / VPN",
    "kw_email": "KW: Email / Outlook",
    "kw_printer": "KW: Printer",
    "kw_hardware": "KW: Hardware",
    "kw_crash_error": "KW: Crash / Error",
    "kw_performance": "KW: Performance",
    "kw_security": "KW: Security",
    "device_os_flag": "Device / OS flag",
    "urgency_score": "Urgency score",
    "log_text_len_scaled": "Text length (log)",
    "ticket_age_scaled": "Ticket age (synthetic)",
    "priority_ord": "Priority (ordinal)",
    "type_change": "Type: Change",
    "type_incident": "Type: Incident",
    "type_problem": "Type: Problem",
    "type_request": "Type: Request",
}

X_r = kb[ROUTER_FEATURES].to_numpy(dtype=np.float64)
y_r = kb["queue_id"].to_numpy()
Xr_tr, Xr_va, yr_tr, yr_va = train_test_split(X_r, y_r, test_size=0.20, stratify=y_r, random_state=SEED)
router_scaler = StandardScaler().fit(Xr_tr)
Xr_tr_s = router_scaler.transform(Xr_tr)
Xr_va_s = router_scaler.transform(Xr_va)

router = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xr_tr_s, yr_tr)
yr_pred = router.predict(Xr_va_s)
router_acc = float(accuracy_score(yr_va, yr_pred))
router_macro_f1 = float(f1_score(yr_va, yr_pred, average="macro"))
router_weighted_f1 = float(f1_score(yr_va, yr_pred, average="weighted"))
majority_floor_va = float(pd.Series(yr_va).value_counts(normalize=True).iloc[0])

router_bal = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED).fit(Xr_tr_s, yr_tr)
yr_pred_bal = router_bal.predict(Xr_va_s)
router_bal_acc = float(accuracy_score(yr_va, yr_pred_bal))
router_bal_macro_f1 = float(f1_score(yr_va, yr_pred_bal, average="macro"))

STATS["router"] = {
    "val_rows": int(len(yr_va)),
    "majority_floor": round(majority_floor_va, 3),
    "accuracy": round(router_acc, 3),
    "macro_f1": round(router_macro_f1, 3),
    "weighted_f1": round(router_weighted_f1, 3),
    "balanced_accuracy": round(router_bal_acc, 3),
    "balanced_macro_f1": round(router_bal_macro_f1, 3),
    "beats_floor": bool(router_acc > 0.457),
}
print("Queue Router:", STATS["router"])
assert router_acc > 0.457, f"Router accuracy {router_acc:.3f} did not beat 0.457 floor!"

# Permutation Importance (10 repeats, macro-F1)
perm = permutation_importance(router, Xr_va_s, yr_va, scoring="f1_macro", n_repeats=10, random_state=SEED)
perm_df = pd.DataFrame({
    "feature": ROUTER_FEATURES,
    "label": [FEATURE_LABELS[f] for f in ROUTER_FEATURES],
    "mean_drop": perm.importances_mean,
    "std": perm.importances_std,
}).sort_values("mean_drop", ascending=False).reset_index(drop=True)
STATS["permutation_importance"] = perm_df.round(5).to_dict(orient="records")
age_rank = int(perm_df.index[perm_df["feature"] == "ticket_age_scaled"][0]) + 1
STATS["ticket_age_rank"] = age_rank
print("\nPermutation Importance (top 8 + ticket_age):")
print(perm_df[["label", "mean_drop", "std"]].head(8).to_string(index=False))
print(f"Ticket age (synthetic control) rank: {age_rank} of {len(perm_df)} (drop = {perm_df.loc[age_rank-1, 'mean_drop']:.5f})")

# --- W2 Figure 3: Permutation Importance ---
fig, ax = plt.subplots(figsize=(9.5, 5.4))
plot_df = perm_df.iloc[::-1]
colors = [RED if f == "ticket_age_scaled" else (ORANGE if f.startswith("type_") or f == "priority_ord" else BLUE)
          for f in plot_df["feature"]]
ax.barh(plot_df["label"], plot_df["mean_drop"], xerr=plot_df["std"], color=colors, alpha=0.88, capsize=3, ecolor="#333333")
ax.axvline(0, color="#333333", linewidth=0.8)
ax.set_xlabel("Mean macro-F1 drop when permuted (10 repeats)")
ax.set_title("Queue Router Feature Importance (Logistic Regression, 80/20 Validation Split)")
ax.legend(handles=[
    Patch(facecolor=BLUE, label="Engineered text/domain features"),
    Patch(facecolor=ORANGE, label="Metadata features (priority, type)"),
    Patch(facecolor=RED, label="Ticket age (synthetic control)"),
], loc="lower right", fontsize=8.5)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_feature_importance.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# --- W2 Figure 4: Router Confusion Matrix ---
cm = confusion_matrix(yr_va, yr_pred)
short_q = ["IT Support", "Product\nSupport", "Outages &\nMaint.", "Technical\nSupport"]
fig, ax = plt.subplots(figsize=(6.8, 5.4))
im = ax.imshow(cm, cmap="Blues")
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        pct = cm[i, j] / cm[i].sum() * 100
        color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
        ax.text(j, i, f"{cm[i, j]}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=9)
ax.set_xticks(range(len(short_q)))
ax.set_yticks(range(len(short_q)))
ax.set_xticklabels(short_q, fontsize=9)
ax.set_yticklabels(short_q, fontsize=9)
ax.set_xlabel("Predicted queue")
ax.set_ylabel("True queue")
ax.set_title(f"Queue Router Confusion Matrix (Acc = {router_acc:.3f}, Macro-F1 = {router_macro_f1:.3f})")
ax.grid(False)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_router_confusion_matrix.png", dpi=180, bbox_inches="tight")
plt.close(fig)


# ==============================================================================
# W3: BUILDING RETRIEVAL INDEXES (TF-IDF + MiniLM + FIELD-COMBINED MiniLM)
# ==============================================================================
print("\n" + "=" * 72)
print("W3: BUILDING RETRIEVAL INDEXES")
print("=" * 72)

# 1. TF-IDF Index (cleaned index_text)
t0 = time.time()
tfidf_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=2)
X_kb_tfidf = tfidf_vec.fit_transform(kb["index_text"])
STATS["tfidf_clean_vocab"] = int(len(tfidf_vec.vocabulary_))
STATS["tfidf_clean_fit_s"] = round(time.time() - t0, 2)
print(f"TF-IDF clean vocab: {STATS['tfidf_clean_vocab']:,} | fit time: {STATS['tfidf_clean_fit_s']}s")

# 2. MiniLM Index: field-combined embedding normalize(E_subject + E_body)
# Why: tickets have a short headline (subject, ~5-8 words) and a verbose body (~57 words).
# Mean-pooling one concatenated string gives the subject <10% of token weight and lets
# boilerplate body prose dilute short-query matches. Averaging normalized subject + body
# embeddings gives equal semantic weight to headline and detail while still storing one
# single (N, 384) float32 checkpoint matrix. We also benchmark single-string MiniLM in ablation!
device = "cuda" if torch.cuda.is_available() else "cpu"
model_path = CACHE_DIR / "all-MiniLM-L6-v2"
emb_model = SentenceTransformer(str(model_path), device=device)

t0 = time.time()
E_kb_concat = emb_model.encode(kb["index_text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
t_concat = time.time() - t0

t1 = time.time()
E_kb_subj = emb_model.encode(kb["subject_idx"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
E_kb_body = emb_model.encode(kb["body_idx"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=False)
E_kb_field = E_kb_subj + E_kb_body
E_kb_field = E_kb_field / np.maximum(np.linalg.norm(E_kb_field, axis=1, keepdims=True), 1e-12)
t_field = time.time() - t1

# Save main checkpoint (field-combined MiniLM)
np.save(OUT_DIR / "kb_embeddings.npy", E_kb_field.astype(np.float32))
np.save(OUT_DIR / "kb_embeddings_concat.npy", E_kb_concat.astype(np.float32))
STATS["minilm_concat_encode_s"] = round(t_concat, 1)
STATS["minilm_field_encode_s"] = round(t_field, 1)
STATS["minilm_device"] = device
STATS["minilm_shape"] = list(E_kb_field.shape)
print(f"MiniLM concat encoded in {t_concat:.1f}s | field-combined (subj+body) in {t_field:.1f}s on {device}")

# Normalize KB keyword vectors for fixed 0.9 / 0.1 re-ranking
kw_norms = np.linalg.norm(KB_KW_MAT, axis=1, keepdims=True)
KB_KW_NORM = np.divide(KB_KW_MAT, kw_norms, out=np.zeros_like(KB_KW_MAT), where=kw_norms > 0)

def apply_keyword_rerank(base_scores: np.ndarray, q_kw_mat: np.ndarray, top_n: int = RERANK_TOP_N) -> np.ndarray:
    """Re-rank top-N candidates per query: 0.9 * retriever_sim + 0.1 * keyword_cosine (fixed in midterm)."""
    q_norms = np.linalg.norm(q_kw_mat, axis=1, keepdims=True)
    q_kw_norm = np.divide(q_kw_mat, q_norms, out=np.zeros_like(q_kw_mat), where=q_norms > 0)
    reranked = base_scores.copy()
    for i in range(base_scores.shape[0]):
        top_idx = np.argpartition(-base_scores[i], top_n)[:top_n]
        kw_sim = KB_KW_NORM[top_idx] @ q_kw_norm[i]
        new_vals = RERANK_ALPHA * base_scores[i, top_idx] + RERANK_BETA * kw_sim
        min_top = float(new_vals.min())
        mask = np.ones(base_scores.shape[1], dtype=bool)
        mask[top_idx] = False
        reranked[i, mask] = np.minimum(reranked[i, mask], min_top - 1e-4)
        reranked[i, top_idx] = new_vals
    return reranked

# Core Assistant Function
SECURITY_ESCALATE_RE = re.compile(
    r"\b(?:phishing|clicked\s+(?:it|a\s+link|the\s+link)|ransomware|malware|trojan|data\s+breach|unauthorized\s+login|compromised)\b",
    re.I,
)

def retrieve(query: str, method: str = "minilm", k: int = TOP_K, use_rerank: bool = True):
    if not isinstance(query, str) or not query.strip():
        return {"error": "Please enter a short description of the IT issue.", "results": []}
    q_redacted = redact_pii(query)
    q_clean = clean_text(q_redacted, strip_boilerplate=True, strip_tokens=True)
    if not q_clean:
        return {"error": "Query contained only boilerplate or whitespace after cleaning.", "results": []}

    q_kw = compute_keyword_vector(q_clean).reshape(1, -1)
    urgency = compute_urgency_score(q_clean, q_redacted)
    dev_flag = compute_device_flag(q_clean)
    sec_alert = bool(SECURITY_ESCALATE_RE.search(q_clean))

    if method == "tfidf":
        q_vec = tfidf_vec.transform([q_clean])
        scores = linear_kernel(q_vec, X_kb_tfidf)
    elif method == "minilm":
        q_emb = emb_model.encode([q_clean], normalize_embeddings=True, show_progress_bar=False)
        scores = q_emb @ E_kb_field.T
    elif method == "minilm_concat":
        q_emb = emb_model.encode([q_clean], normalize_embeddings=True, show_progress_bar=False)
        scores = q_emb @ E_kb_concat.T
    else:
        raise ValueError(f"Unknown method: {method}")

    base_s = scores[0].copy()
    final_scores = apply_keyword_rerank(scores, q_kw)[0] if use_rerank else base_s
    top_idx = np.argsort(-final_scores)[:k]

    hits = []
    for rank, idx in enumerate(top_idx, start=1):
        row = kb.iloc[idx]
        hits.append({
            "rank": rank,
            "ticket_id": int(row["ticket_id"]),
            "source": str(row["source"]),
            "score": round(float(final_scores[idx]), 4),
            "base_sim": round(float(base_s[idx]), 4),
            "queue": str(row["queue"]),
            "priority": str(row["priority"]),
            "tag_1": str(row["tag_1"]),
            "subject": str(row["subject_redacted"]),
            "fix_steps": str(row["answer_display"]),
        })

    urgency_label = "HIGH" if urgency >= 0.50 else ("MEDIUM" if urgency >= 0.25 else "LOW")
    return {
        "query_redacted": q_redacted,
        "query_clean": q_clean,
        "method": method,
        "use_rerank": use_rerank,
        "suggested_queue": hits[0]["queue"],
        "urgency_score": urgency,
        "urgency_label": urgency_label,
        "device_os_flag": dev_flag,
        "security_escalation": sec_alert,
        "results": hits,
    }


# ==============================================================================
# W4: EVALUATION, BOOTSTRAP CIs, REDACTION TESTS, LATENCY & ERROR ANALYSIS
# ==============================================================================
print("\n" + "=" * 72)
print("W4: EVALUATION & TESTING")
print("=" * 72)

# --- 4.1 Held-out 300 HF queries under strict relevance rule ---
mlb_eval = MultiLabelBinarizer(sparse_output=True).fit(list(kb["tags"]) + list(test_hf["tags"]))
T_kb_ev = mlb_eval.transform(kb["tags"]).astype(np.int32)
T_q_ev = mlb_eval.transform(test_hf["tags"]).astype(np.int32)
shared = (T_q_ev @ T_kb_ev.T).toarray()
size_q = np.asarray(T_q_ev.sum(axis=1)).ravel()[:, None]
size_kb = np.asarray(T_kb_ev.sum(axis=1)).ravel()[None, :]
jaccard = shared / np.maximum(size_q + size_kb - shared, 1)
same_queue = test_hf["queue"].to_numpy()[:, None] == kb["queue"].to_numpy()[None, :]
same_tag1 = test_hf["tag_1"].str.lower().to_numpy()[:, None] == kb["tag_1"].str.lower().to_numpy()[None, :]

REL_STRICT = same_queue & same_tag1 & (jaccard >= 0.5)
kb_queue_arr = kb["queue"].to_numpy()
test_queue_arr = test_hf["queue"].to_numpy()

STATS["strict_rule_300"] = {
    "median_relevant": int(np.median(REL_STRICT.sum(axis=1))),
    "share_no_relevant": round(float((REL_STRICT.sum(axis=1) == 0).mean()), 3),
    "majority_queue_rate": round(float(test_hf["queue"].value_counts(normalize=True).iloc[0]), 3),
}

def evaluate_matrix(scores, rel, ks=(1, 3, 5, 10)):
    top = np.argsort(-scores, axis=1)[:, :10]
    hits = np.take_along_axis(rel, top, axis=1)
    out = {f"Recall@{k}": round(float(hits[:, :k].any(axis=1).mean()), 3) for k in ks}
    first = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, np.inf)
    rr = np.where(np.isfinite(first), 1.0 / first, 0.0)
    out["MRR@10"] = round(float(np.mean(rr)), 3)
    out["Top1_category_acc"] = round(float((kb_queue_arr[top[:, 0]] == test_queue_arr).mean()), 3)
    per_q = {
        "r1": hits[:, :1].any(axis=1).astype(float),
        "r5": hits[:, :5].any(axis=1).astype(float),
        "mrr10": rr,
        "top1_cat": (kb_queue_arr[top[:, 0]] == test_queue_arr).astype(float),
        "top_idx": top,
    }
    return out, per_q

# Score all configurations on 300 held-out queries
kb_raw_text = (kb["subject"].fillna("") + " " + kb["body"].fillna("")).str.lower()
tfidf_raw_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, min_df=2)
X_kb_raw = tfidf_raw_vec.fit_transform(kb_raw_text)
scores_tfidf_raw = linear_kernel(tfidf_raw_vec.transform(test_hf["query_raw"].str.lower()), X_kb_raw)

scores_tfidf = linear_kernel(tfidf_vec.transform(test_hf["query_clean"]), X_kb_tfidf)
scores_tfidf_rr = apply_keyword_rerank(scores_tfidf, TEST_Q_KW_MAT)

E_q_hf = emb_model.encode(test_hf["query_clean"].tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
scores_minilm_concat = E_q_hf @ E_kb_concat.T
scores_minilm_concat_rr = apply_keyword_rerank(scores_minilm_concat, TEST_Q_KW_MAT)
scores_minilm_field = E_q_hf @ E_kb_field.T
scores_minilm_field_rr = apply_keyword_rerank(scores_minilm_field, TEST_Q_KW_MAT)
scores_random = rng.random(scores_tfidf.shape)

eval_configs = [
    ("Random", scores_random),
    ("TF-IDF (raw)", scores_tfidf_raw),
    ("TF-IDF (clean)", scores_tfidf),
    ("TF-IDF (clean + rerank)", scores_tfidf_rr),
    ("MiniLM concat (clean)", scores_minilm_concat),
    ("MiniLM concat (clean + rerank)", scores_minilm_concat_rr),
    ("MiniLM field (clean)", scores_minilm_field),
    ("MiniLM field (clean + rerank)", scores_minilm_field_rr),
]

eval_table = {}
per_q_store = {}
for label, sc in eval_configs:
    metrics, pq = evaluate_matrix(sc, REL_STRICT)
    eval_table[label] = metrics
    per_q_store[label] = pq

eval_df = pd.DataFrame(eval_table).T
STATS["eval_300"] = eval_table
print("\n300 Held-Out Queries (Strict Rule: same queue + same tag_1 + Jaccard >= 0.5):")
print(eval_df.to_string())

# Paired Bootstrap (1,000 resamples) for 95% CI
def paired_bootstrap_ci(a_vals, b_vals, n_boot=1000, seed=SEED):
    b_rng = np.random.default_rng(seed)
    n = len(a_vals)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = b_rng.integers(0, n, size=n)
        diffs[i] = a_vals[idx].mean() - b_vals[idx].mean()
    return {
        "diff": round(float(a_vals.mean() - b_vals.mean()), 4),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
        "clears_zero": bool(np.percentile(diffs, 2.5) > 0),
    }

boot_results = {
    "minilm_field_rr_minus_tfidf_rr_R5": paired_bootstrap_ci(
        per_q_store["MiniLM field (clean + rerank)"]["r5"], per_q_store["TF-IDF (clean + rerank)"]["r5"]
    ),
    "minilm_field_rr_minus_tfidf_rr_MRR10": paired_bootstrap_ci(
        per_q_store["MiniLM field (clean + rerank)"]["mrr10"], per_q_store["TF-IDF (clean + rerank)"]["mrr10"]
    ),
    "minilm_field_minus_tfidf_clean_R5": paired_bootstrap_ci(
        per_q_store["MiniLM field (clean)"]["r5"], per_q_store["TF-IDF (clean)"]["r5"]
    ),
    "minilm_field_minus_tfidf_clean_MRR10": paired_bootstrap_ci(
        per_q_store["MiniLM field (clean)"]["mrr10"], per_q_store["TF-IDF (clean)"]["mrr10"]
    ),
    "minilm_field_minus_concat_R5": paired_bootstrap_ci(
        per_q_store["MiniLM field (clean)"]["r5"], per_q_store["MiniLM concat (clean)"]["r5"]
    ),
    "minilm_field_rr_minus_no_rr_R5": paired_bootstrap_ci(
        per_q_store["MiniLM field (clean + rerank)"]["r5"], per_q_store["MiniLM field (clean)"]["r5"]
    ),
}
STATS["bootstrap_ci"] = boot_results
print("\nPaired Bootstrap 95% CIs (1,000 resamples):")
print(json.dumps(boot_results, indent=2))

# --- 4.2 Hand-Written 30 Evaluation Queries + Lexical Overlap Audit ---
with open(BASE_DIR / "eval_queries_30.json", "r", encoding="utf-8") as f:
    hq_list = json.load(f)

STOP = {"a", "an", "the", "to", "for", "of", "in", "on", "at", "is", "are", "was", "be", "and", "or",
        "my", "i", "it", "this", "that", "with", "from", "when", "but", "not", "by", "as", "into",
        "our", "we", "me", "i'm", "can't", "won't", "hasn't", "after", "since", "every", "all", "no"}
def content_tokens(s):
    return set(re.findall(r"[a-z0-9]+", s.lower())) - STOP

supp_18_q = [q for q in hq_list if q["category"] in {"outlook", "vpn", "printer", "password", "mfa", "wifi"}]
supp_kb_tok_sets = [content_tokens(t) for t in (supp_df["subject"] + " " + supp_df["body"]).tolist()]
max_jaccards = [max(len(content_tokens(q["query"]) & kt) / max(len(content_tokens(q["query"]) | kt), 1)
                    for kt in supp_kb_tok_sets) for q in supp_18_q]
mean_jaccards = [float(np.mean([len(content_tokens(q["query"]) & kt) / max(len(content_tokens(q["query"]) | kt), 1)
                                for kt in supp_kb_tok_sets])) for q in supp_18_q]
STATS["lexical_overlap_18q_vs_60supp"] = {
    "mean_max_jaccard": round(float(np.mean(max_jaccards)), 3),
    "median_max_jaccard": round(float(np.median(max_jaccards)), 3),
    "overall_mean_jaccard": round(float(np.mean(mean_jaccards)), 4),
}
print("\nLexical overlap (18 supplement queries vs 60 supplement tickets):", STATS["lexical_overlap_18q_vs_60supp"])

hq_df = pd.DataFrame(hq_list)
hq_df["query_clean"] = hq_df["query"].map(lambda x: clean_text(redact_pii(x), strip_boilerplate=True, strip_tokens=True))
hq_df["tags"] = hq_df["expected_tags"].map(lambda ts: {t.lower() for t in ts})
hq_kw = np.vstack([compute_keyword_vector(t) for t in hq_df["query_clean"]])

hq_tfidf_s = linear_kernel(tfidf_vec.transform(hq_df["query_clean"]), X_kb_tfidf)
hq_tfidf_rr = apply_keyword_rerank(hq_tfidf_s, hq_kw)
E_hq = emb_model.encode(hq_df["query_clean"].tolist(), normalize_embeddings=True, show_progress_bar=False)
hq_minilm_s = E_hq @ E_kb_field.T
hq_minilm_rr = apply_keyword_rerank(hq_minilm_s, hq_kw)

hq_rel = np.zeros((len(hq_df), len(kb)), dtype=bool)
kb_tags_list = kb["tags"].tolist()
for i, row in hq_df.iterrows():
    exp_tags = row["tags"]
    exp_q = row["expected_queue"]
    prim_tag = row["expected_tags"][0].lower()
    for j, ktags in enumerate(kb_tags_list):
        if len(exp_tags & ktags) >= 2 or (kb_queue_arr[j] == exp_q and prim_tag in ktags):
            hq_rel[i, j] = True

def eval_hq_matrix(scores):
    top = np.argsort(-scores, axis=1)[:, :10]
    hits = np.take_along_axis(hq_rel, top, axis=1)
    first = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, np.inf)
    rr = np.where(np.isfinite(first), 1.0 / first, 0.0)
    return {
        "Recall@1": round(float(hits[:, :1].any(axis=1).mean()), 3),
        "Recall@3": round(float(hits[:, :3].any(axis=1).mean()), 3),
        "Recall@5": round(float(hits[:, :5].any(axis=1).mean()), 3),
        "MRR@10": round(float(np.mean(rr)), 3),
        "Top1_category_acc": round(float((kb_queue_arr[top[:, 0]] == hq_df["expected_queue"].to_numpy()).mean()), 3),
    }

hq_eval = {
    "TF-IDF (clean)": eval_hq_matrix(hq_tfidf_s),
    "TF-IDF (clean + rerank)": eval_hq_matrix(hq_tfidf_rr),
    "MiniLM field (clean)": eval_hq_matrix(hq_minilm_s),
    "MiniLM field (clean + rerank)": eval_hq_matrix(hq_minilm_rr),
}
STATS["eval_30_handwritten"] = hq_eval
print("\n30 Hand-Written Queries:")
print(pd.DataFrame(hq_eval).T.to_string())

# Detailed Top-3 outputs for all 30 hand-written queries + 5 Demo Queries
hq_details = []
for i, row in hq_df.iterrows():
    res_minilm = retrieve(row["query"], method="minilm", k=3, use_rerank=True)
    res_tfidf = retrieve(row["query"], method="tfidf", k=3, use_rerank=True)
    top3_rel_m = [bool(hq_rel[i, kb.index[kb["ticket_id"] == h["ticket_id"]][0]]) for h in res_minilm["results"]]
    top3_rel_t = [bool(hq_rel[i, kb.index[kb["ticket_id"] == h["ticket_id"]][0]]) for h in res_tfidf["results"]]
    hq_details.append({
        "query_id": row["query_id"],
        "category": row["category"],
        "is_demo": bool(row["is_demo"]),
        "query": row["query"],
        "expected_queue": row["expected_queue"],
        "minilm": res_minilm,
        "tfidf": res_tfidf,
        "minilm_top3_relevant": top3_rel_m,
        "tfidf_top3_relevant": top3_rel_t,
    })

with open(OUT_DIR / "hq_30_detailed.json", "w", encoding="utf-8") as f:
    json.dump(hq_details, f, indent=2)

print("\n5 Locked Demo Queries (MiniLM field + rerank vs TF-IDF + rerank):")
for d in [x for x in hq_details if x["is_demo"]]:
    m0 = d["minilm"]["results"][0]
    t0_hit = d["tfidf"]["results"][0]
    print(f"  [{d['query_id']}] {d['query']}")
    print(f"    MiniLM -> Q={d['minilm']['suggested_queue']} | Urg={d['minilm']['urgency_score']} ({d['minilm']['urgency_label']}) | Dev={d['minilm']['device_os_flag']} | SecEsc={d['minilm']['security_escalation']}")
    print(f"             #1 ({m0['score']:.3f}, {m0['source']}): {m0['subject']}")
    print(f"    TF-IDF -> Q={d['tfidf']['suggested_queue']} | #1 ({t0_hit['score']:.3f}, {t0_hit['source']}): {t0_hit['subject']}")

# --- 4.3 Redaction Unit Tests (60 injected PII + 200 unique clean technical sentences) ---
INJECTED_PII = (
    [f"Please contact user{i}.dept@corp-example{i}.com regarding ticket." for i in range(1, 16)] +
    [f"Firewall blocked traffic from 10.24.{i}.{10 + i} on VLAN 4." for i in range(1, 16)] +
    [
        "Call back at 713-555-0142 after noon.",
        "Desk line is (281) 555-0198 ext 4.",
        "Mobile number +1-832-555-0117 for MFA check.",
        "Vendor support 800-555-0175 opened a case.",
        "Reach me on +44 20 7946 0958 today.",
        "Direct line 346.555.0129 is active.",
        "Help desk callback (713) 555-0166 requested.",
        "Pager number +1 281 555 0183 alerted.",
        "Office phone 512-555-0104 not ringing.",
        "Secondary contact +49 30 9018 2012 listed.",
        "Branch line (469) 555-0133 forwarded.",
        "Call 214-555-0155 before restarting server.",
        "On-call engineer at +1-713-555-0190 confirmed.",
        "Fax line 832.555.0171 jammed again.",
        "Toll free 1-888-555-0122 returned busy tone.",
    ] +
    [f"Switch port Gi1/0/{i} learned MAC 00:1A:2B:3C:{i:02X}:{(i*7)%256:02X} on access VLAN." for i in range(1, 16)]
)
assert len(INJECTED_PII) == 60
pii_masked = 0
for idx_p, s in enumerate(INJECTED_PII):
    red = redact_pii(s)
    if idx_p < 15:
        ok = "[EMAIL]" in red and "@" not in red
    elif idx_p < 30:
        ok = "[IP]" in red and not RE_IPV4.search(red)
    elif idx_p < 45:
        ok = "[PHONE]" in red and not RE_PHONE.search(red)
    else:
        ok = "[MAC]" in red and not RE_MAC.search(red)
    pii_masked += int(ok)

# 200 distinct realistic technical sentences (versions, drivers, hex errors, KB IDs, ports, timestamps, builds, CVEs)
CLEAN_PATTERNS = [
    "Windows 11 23H2 build 22631.{a} failed to install cumulative update KB503{b}.",
    "Outlook version 16.0.{b} threw error 0x8009{c:04x} during Modern Auth refresh.",
    "Apache Tomcat 9.0.{a} returned HTTP 500 on TCP port {p} after TLS 1.3 renewal.",
    "Python 3.13.{d} virtual environment exited with status code {a} during wheel build.",
    "Cisco AnyConnect client 4.10.{b} dropped DTLS tunnel on UDP port 443 after {a}0 seconds.",
    "HP LaserJet M{a}8 displayed fuser alert 13.B9 on Tray 2 with PCL6 driver 7.{d}.0.{a}.",
    "PostgreSQL 16.{d} vacuum worker reported deadlock on shard {a} after {b}ms.",
    "Active Directory Event ID 4740 logged account lockout on DC0{d} at 14:{m:02d} UTC.",
    "macOS Sonoma 14.{d}.1 Keychain Access prompt looped after SSO password rotation.",
    "Intel Wi-Fi 6E AX211 driver 23.30.0.{d} dropped 5GHz 802.11ax link after standby.",
    "Microsoft Teams client 24060.{b} froze screen sharing on DisplayPort 1.4 monitor.",
    "BitLocker TPM 2.0 PCR7 validation failed after Dell BIOS version 1.{a}.0 flash.",
    "Exchange Online returned NDR 550 5.7.26 because SPF DNS lookups exceeded {a} records.",
    "Print Spooler spoolsv.exe faulted with 0x0000011b on shared queue PRN-FL{d}-0{d}.",
    "Ubuntu 24.04 LTS SSSD daemon failed Kerberos ticket renewal with error -176532{a}.",
    "Chrome version 123.0.{b}.{a} rejected SHA-256 leaf certificate missing SAN entry.",
    "Kubernetes pod crashloopbackoff with OOMKilled exit 137 at {b}Mi memory limit.",
    "Zebra ZT410 thermal printer firmware 75.20.{a} calibrated 4x6 shipping stock.",
    "Defender EDR quarantined CVE-2024-{b} test artifact in C:\\Temp\\scan_{a}.bin.",
    "Entra ID Conditional Access returned AADSTS53003 on policy revision {d}.{a}.",
]
CLEAN_200 = []
for i in range(200):
    tpl = CLEAN_PATTERNS[i % 20]
    CLEAN_200.append(tpl.format(a=10 + (i % 80), b=1000 + i * 7, c=0x0010 + i, d=1 + (i % 9), m=i % 60, p=8000 + i))

fp_examples = [(s, redact_pii(s)) for s in CLEAN_200 if redact_pii(s) != s]
fp_changed = len(fp_examples)
fp_rate = round(fp_changed / len(CLEAN_200) * 100, 2)
STATS["redaction_tests"] = {
    "injected_masked": pii_masked,
    "injected_total": len(INJECTED_PII),
    "injected_recall_pct": round(pii_masked / len(INJECTED_PII) * 100, 2),
    "clean_changed": fp_changed,
    "clean_total": len(CLEAN_200),
    "clean_fp_pct": fp_rate,
    "fp_examples": fp_examples[:5],
}
print("\nRedaction Tests:", STATS["redaction_tests"])
assert pii_masked == 60, f"Redaction missed PII: {pii_masked}/60"
assert fp_rate <= 2.0, f"Redaction FP rate too high: {fp_rate}%"

# --- 4.4 CPU Latency Benchmark (30 queries online path) ---
lat_minilm = []
lat_tfidf = []
_ = retrieve(hq_df["query"].iloc[0], method="minilm", k=3, use_rerank=True)
_ = retrieve(hq_df["query"].iloc[0], method="tfidf", k=3, use_rerank=True)
for q in hq_df["query"]:
    t0 = time.perf_counter()
    _ = retrieve(q, method="minilm", k=3, use_rerank=True)
    lat_minilm.append((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    _ = retrieve(q, method="tfidf", k=3, use_rerank=True)
    lat_tfidf.append((time.perf_counter() - t0) * 1000)

STATS["latency_ms_cpu"] = {
    "minilm_mean_ms": round(float(np.mean(lat_minilm)), 2),
    "minilm_p95_ms": round(float(np.percentile(lat_minilm, 95)), 2),
    "tfidf_mean_ms": round(float(np.mean(lat_tfidf)), 2),
    "tfidf_p95_ms": round(float(np.percentile(lat_tfidf, 95)), 2),
    "under_1000ms": bool(np.percentile(lat_minilm, 95) < 1000.0),
}
print("\nCPU Per-Query Latency (ms):", STATS["latency_ms_cpu"])

# --- 4.5 Interface Edge-Case Tests ---
edge_empty = retrieve("   ")
edge_pii = retrieve("My laptop 192.168.10.45 won't connect to VPN, email devin.test@hccs.edu or call 713-555-0199")
assert "error" in edge_empty
assert "[IP]" in edge_pii["query_redacted"] and "[EMAIL]" in edge_pii["query_redacted"] and "[PHONE]" in edge_pii["query_redacted"]
assert "192.168.10.45" not in edge_pii["query_redacted"] and "devin.test@hccs.edu" not in edge_pii["query_redacted"]
STATS["edge_case_tests"] = {
    "empty_handled": True,
    "pii_query_redacted": edge_pii["query_redacted"],
}

# --- 4.6 Error Analysis of 20 Failed Queries (MiniLM field + rerank misses on Recall@5) ---
r5_flags = per_q_store["MiniLM field (clean + rerank)"]["r5"]
top_idx_m = per_q_store["MiniLM field (clean + rerank)"]["top_idx"]
failed_indices = np.where(r5_flags == 0)[0]
print(f"\nTotal MiniLM field+rerank Recall@5 failures on 300 queries: {len(failed_indices)}")

fail_sample_rng = np.random.default_rng(SEED)
sample_fail_idx = sorted(fail_sample_rng.choice(failed_indices, size=min(20, len(failed_indices)), replace=False).tolist())

BOILER_WORDS = {"seeking", "assistance", "request", "inquiry", "information", "clarification", "guidance", "help", "support", "problem", "issue"}
error_cases = []
for q_i in sample_fail_idx:
    q_row = test_hf.iloc[q_i]
    n_rel = int(REL_STRICT[q_i].sum())
    top1_kb_idx = int(top_idx_m[q_i, 0])
    top1_row = kb.iloc[top1_kb_idx]
    q_tags = q_row["tags"]
    t_tags = top1_row["tags"]
    tag_jacc = len(q_tags & t_tags) / max(len(q_tags | t_tags), 1)
    q_toks = content_tokens(q_row["query_clean"])
    t_toks = content_tokens(top1_row["index_text"])
    lex_overlap = len(q_toks & t_toks) / max(len(q_toks), 1)
    boiler_ratio = len(q_toks & BOILER_WORDS) / max(len(q_toks), 1)

    if n_rel == 0:
        err_type = "no relevant ticket"
        note = "Zero KB tickets satisfy queue + tag_1 + Jaccard >= 0.5."
    elif (top1_row["queue"] != q_row["queue"]) and (
        str(top1_row["tag_1"]).lower() == str(q_row["tag_1"]).lower() or tag_jacc >= 0.4
    ):
        err_type = "wrong queue"
        note = f"Right topic ({top1_row['tag_1']}), routed to {top1_row['queue']} instead of {q_row['queue']}."
    elif boiler_ratio >= 0.25 or len(q_row["query_clean"].split()) <= 5:
        err_type = "boilerplate match"
        note = "Short or generic phrasing matched a broad support template."
    else:
        err_type = "vocabulary gap"
        note = f"Query wording diverged from KB tickets (token overlap {lex_overlap:.2f}, tag Jaccard {tag_jacc:.2f})."

    error_cases.append({
        "test_idx": int(q_i),
        "query": q_row["query_clean"][:110],
        "true_queue": q_row["queue"],
        "true_tag1": q_row["tag_1"],
        "n_relevant_kb": n_rel,
        "top1_queue": top1_row["queue"],
        "top1_tag1": top1_row["tag_1"],
        "top1_subject": top1_row["subject_clean"][:80],
        "error_category": err_type,
        "note": note,
    })

err_counts = dict(Counter(e["error_category"] for e in error_cases))
STATS["error_analysis_20"] = {"counts": err_counts, "cases": error_cases}
print("20-Failure Error Analysis Breakdown:", err_counts)
pd.DataFrame(error_cases).to_csv(OUT_DIR / "error_analysis_20.csv", index=False)

# --- W4 Figure 5: Retrieval Comparison Bar Chart (300 Held-Out Queries) ---
fig, ax = plt.subplots(figsize=(10.8, 4.9))
methods_plot = [
    "Random",
    "TF-IDF (raw)",
    "TF-IDF (clean)",
    "TF-IDF (clean + rerank)",
    "MiniLM concat (clean)",
    "MiniLM field (clean)",
    "MiniLM field (clean + rerank)",
]
metrics_plot = ["Recall@1", "Recall@5", "MRR@10", "Top1_category_acc"]
metric_labels = ["Recall@1", "Recall@5 (headline)", "MRR@10", "Top-1 Queue Acc"]
bar_colors = [GRAY, "#BDD7E7", "#6BAED6", BLUE, "#FDBE85", "#FD8D3C", "#D94701"]

x = np.arange(len(metrics_plot))
w = 0.115
for i, m in enumerate(methods_plot):
    vals = [eval_table[m][k] for k in metrics_plot]
    offset = (i - (len(methods_plot) - 1) / 2) * w
    bars = ax.bar(x + offset, vals, width=w, color=bar_colors[i], label=m)
    if m in ("TF-IDF (clean + rerank)", "MiniLM field (clean + rerank)"):
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

ax.axhline(0.457, color=RED, linestyle="--", linewidth=1.0, alpha=0.75, label="Majority-queue floor (0.457)")
ax.set_xticks(x)
ax.set_xticklabels(metric_labels, fontsize=9.5)
ax.set_ylabel("Score")
ax.set_ylim(0, 0.82)
ax.set_title("Retrieval Performance on 300 Held-Out Queries (Strict Relevance Rule)")
ax.legend(ncol=2, fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_retrieval_comparison.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# --- W4 Figure 6: 30 Hand-Written Query Comparison & 20-Failure Error Breakdown ---
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
hq_keys = ["Recall@1", "Recall@3", "Recall@5", "MRR@10", "Top1_category_acc"]
hq_lbls = ["R@1", "R@3", "R@5", "MRR@10", "Top-1\nQueue"]
x_hq = np.arange(len(hq_keys))
w2 = 0.34
v_t = [hq_eval["TF-IDF (clean + rerank)"][k] for k in hq_keys]
v_m = [hq_eval["MiniLM field (clean + rerank)"][k] for k in hq_keys]
axes[0].bar(x_hq - w2/2, v_t, width=w2, color=BLUE, label="TF-IDF (clean + rerank)")
axes[0].bar(x_hq + w2/2, v_m, width=w2, color=ORANGE, label="MiniLM field (clean + rerank)")
for i in range(len(hq_keys)):
    axes[0].text(i - w2/2, v_t[i] + 0.015, f"{v_t[i]:.2f}", ha="center", va="bottom", fontsize=8)
    axes[0].text(i + w2/2, v_m[i] + 0.015, f"{v_m[i]:.2f}", ha="center", va="bottom", fontsize=8)
axes[0].set_xticks(x_hq)
axes[0].set_xticklabels(hq_lbls, fontsize=9)
axes[0].set_ylim(0, 1.13)
axes[0].set_ylabel("Score")
axes[0].set_title("A. 30 Hand-Written Tier 1 Queries (low lexical overlap)")
axes[0].legend(fontsize=8.5, loc="lower right")

cats = ["wrong queue", "vocabulary gap", "boilerplate match", "no relevant ticket"]
cat_labels = ["Wrong queue\n(overlapping)", "Vocabulary\ngap", "Boilerplate /\nshort query", "No relevant\nticket in KB"]
c_vals = [err_counts.get(c, 0) for c in cats]
axes[1].barh(cat_labels[::-1], c_vals[::-1], color=[GRAY, ORANGE, RED, BLUE], alpha=0.88)
for i, v in enumerate(c_vals[::-1]):
    axes[1].text(v + 0.2, i, f"{v} ({v/20*100:.0f}%)", va="center", fontsize=9)
axes[1].set_xlim(0, max(c_vals) + 4.0)
axes[1].set_xlabel("Count (out of 20 sampled Recall@5 misses)")
axes[1].set_title("B. Error Analysis of 20 Failed Held-Out Queries")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_handwritten_and_errors.png", dpi=180, bbox_inches="tight")
plt.close(fig)

STATS["ram_used_gb"] = round(psutil.Process().memory_info().rss / 1e9, 2)
STATS["total_runtime_s"] = round(time.time() - t_start, 1)

with open(OUT_DIR / "pipeline_results.json", "w", encoding="utf-8") as f:
    json.dump(STATS, f, indent=2, default=str)

print("\n" + "=" * 72)
print(f"ALL ASSERTIONS PASSED! Total runtime: {STATS['total_runtime_s']}s | Peak RAM: {STATS['ram_used_gb']} GB")
print("=" * 72)
