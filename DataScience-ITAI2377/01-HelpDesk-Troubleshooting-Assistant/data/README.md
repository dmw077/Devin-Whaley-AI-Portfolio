# Data Access & Schema Notes

## Public Dataset (Downloaded Automatically)
- **Source:** [`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) on Hugging Face (CC BY-NC 4.0).
- **Load command (no login or API key needed):**
  ```python
  from datasets import load_dataset
  ds = load_dataset("Tobi-Bueck/customer-support-tickets", split="train")
  ```
- Raw corpus size is 61,765 tickets (~53 MB). Large parquet/embedding caches are excluded from Git via `.gitignore` and rebuilt automatically when you run the notebook or `run_pipeline.py`.

## Included Sample & Synthetic Files
- **`tier1_supplement_60.json`** — 60 hand-written Tier 1 resolved tickets (10 each across VPN, printers, MFA/login, Outlook/email, passwords, and Wi-Fi), tagged `source = synthetic_kb`.
- **`eval_queries_30.json`** — 30 hand-written evaluation queries labeled with expected queue and tags (written to test low-overlap semantic phrasing; mean max Jaccard overlap with the supplement is `0.109`).
- **`sample_10_processed.csv`** — 10-row sample of the cleaned, imputed, encoded, and scaled knowledge-base feature table.
