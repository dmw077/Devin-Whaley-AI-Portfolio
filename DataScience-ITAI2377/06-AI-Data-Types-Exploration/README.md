# Understanding AI Data Types — Tabular, Image & Text Exploration (Lab 02)

**Author:** Devin Whaley — ITAI 2377, Houston City College  
**Source Code:** [L02_Devin_Whaley_ITAI_2377.ipynb](L02_Devin_Whaley_ITAI_2377.ipynb)

---

## Problem Statement

Before training any model, you have to inspect what the raw data actually looks like—file layout, encoding quirks, missing keys, outliers, class balance, and resolution limits. This foundational lab audits three core AI modalities side by side: structured retail transactions, small labeled color images, and unstructured news text.

---

## Approach & Methodology

1. **Structured Data (UCI Online Retail):** Audited the course dataset repository, resolved file-name mismatches (`Online Retail.csv` with UTF-8 BOM handled via `encoding="utf-8-sig"`), parsed invoice timestamps, checked missing `CustomerID` rates and negative return quantities, and aggregated revenue by product, country, and month.
2. **Image Data (CIFAR-10):** Loaded 60,000 `32x32x3` images across 10 classes using both **TensorFlow/Keras** and **PyTorch/TorchVision**, built a balanced 10-image-per-class grid, and inspected visual ambiguity at low resolution.
3. **Text Data (BBC News):** Loaded `bbc-news-data.csv`, examined category counts, sample articles, and word-length distributions across topics, and analyzed why sarcasm and context remain hard for bag-of-words models.

---

## Key Findings & Learning Outcomes

- **Real tables need auditing before modeling:** Roughly 25% of retail rows had no `CustomerID` (blocking customer-level history features), negative `Quantity` entries represented returns/cancellations rather than sales, and revenue skewed heavily toward UK buyers with a strong November seasonal spike.
- **Data quality beats assumptions:** Checking actual repository filenames and encoding prevented silent loading errors—a habit that carried directly into later labs and the final capstone.

---

## Dependencies & Data Access

- **Dependencies:** See [`requirements.txt`](requirements.txt) (`pandas`, `numpy`, `matplotlib`, `tensorflow`, `torch`, `torchvision`).
- **Datasets:** Clones `https://github.com/patitimoner/itai2377-datasets.git` automatically; CIFAR-10 loads directly via Keras and TorchVision.
