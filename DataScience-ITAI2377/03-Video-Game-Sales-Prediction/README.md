# Video Game Sales Prediction — Imbalanced Classification & Tuning (Lab 08)

**Author:** Devin Whaley — ITAI 2377, Houston City College  
**Source Code:** [L08_Notebook_DevinWhaley_ITAI2377.ipynb](L08_Notebook_DevinWhaley_ITAI2377.ipynb)  
**Colab Version:** [Open in Google Colab](https://colab.research.google.com/drive/190ogi3X4Lbj9g_2PZrUqTrVIbptQuFN3)

---

## Problem Statement

Predict whether a video game will become a commercial "hit" (defined as > 1 million units sold worldwide) using **only information known before launch**. In the 16,598-game dataset, median sales are 0.17 million and only **2,054 games (12.4%)** cross 1 million units—meaning a dummy classifier that always predicts "not a hit" already scores **87.6% accuracy**.

---

## Approach & Methodology

1. **Reproducible Data Acquisition:** Replaced the broken Kaggle login download with an MD5-verified download of `vgsales.csv` from Zenodo (with GitHub fallback), confirming byte-for-byte integrity (`67fa6f5efdc100db4586aa80556e8620`).
2. **Target Leakage Audit:** Verified mathematically that `Rank` is monotonically sorted by `Global_Sales` and that `NA_Sales + EU_Sales + JP_Sales + Other_Sales` equals `Global_Sales` within `0.02M` rounding. Dropped `Rank`, `Name`, all four regional sales columns, and `Global_Sales` so the model only sees pre-release inputs (`Platform`, `Year`, `Genre`, `Publisher`).
3. **Domain-Aware Imputation:** Filled 271 missing `Year` values with each console's median release year (`NES`: 1986.5, `PS2`: 2005.0, `Wii`: 2009.0, `PS4`: 2015.0) instead of a single global median, and grouped 58 missing publishers into the existing `'Unknown'` category—preserving rows whose hit rate (8.1%) differed from complete rows (12.4%).
4. **Leak-Free Feature Engineering:** Skipped the leaky regional-sales sum and engineered `Publisher_Games` (catalog size) and `Platform_Games` (console library size). Label-encoded categorical columns (`31` platforms, `12` genres, `578` publishers) to avoid 600+ sparse one-hot columns for a tree model.
5. **Evaluation & Hyperparameter Tuning:** Stratified 80/20 split (`13,278` train / `3,320` test, 12.4% hits in both). Evaluated default `DecisionTreeClassifier` via 5-fold stratified CV on F1 and ROC-AUC, then ran a 384-combination × 5-fold (**1,920-fit**) `GridSearchCV` optimizing F1 over `max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`, and `class_weight`.

---

## Results & Evaluation

Best hyperparameters: `class_weight='balanced'`, `criterion='entropy'`, `max_depth=15`, `min_samples_leaf=10`, `min_samples_split=2` (5-fold CV F1 improved `0.329 ± 0.025` → **`0.405`**).

| Metric (Held-Out Test Set, $N=3,320$) | Majority Baseline | Default Tree (depth 28, 2,198 leaves) | Tuned Tree (depth 15, 550 leaves) | Change |
|---|---:|---:|---:|---:|
| Accuracy | 0.876 | 0.867 | 0.745 | -0.122 |
| Precision | — | 0.450 | 0.290 | -0.160 |
| **Recall** | 0.000 | 0.341 (140 / 411 hits) | **0.732 (301 / 411 hits)** | **+0.392** |
| **F1 Score** | 0.000 | 0.388 | **0.415** | **+0.028** |
| **ROC-AUC** | 0.500 | 0.701 | **0.806** | **+0.105** |

- **Feature Importance (Tuned Tree):** `Publisher_Games` (`0.286`) > `Year` (`0.196`) > `Genre` (`0.155`) > `Publisher` (`0.147`) > `Platform` (`0.110`) > `Platform_Games` (`0.106`).
- **Sanity Checks:** Hit rates rise from `4.3%` for the smallest publisher quartile to `19.8%` for the 3rd quartile, and genre hit rates range from `22.0%` (`Platform`) and `18.9%` (`Shooter`) down to `3.3%` (`Adventure`).

---

## Learning Outcomes

- **Accuracy misleads on imbalanced targets:** The default tree looked strong at `86.7%` accuracy while performing worse than always predicting "not a hit" (`87.6%`) and missing 66% of actual hits. The tuned tree had lower accuracy (`74.5%`) yet jumped `+0.105` in threshold-free ROC-AUC and caught more than twice as many hits.
- **Stop target leakage early:** Checking correlations between `Rank`/regional sales and `Global_Sales` caught shortcuts that would have made offline metrics fake.
- **Read impurity importance with caution:** High-cardinality features (`Publisher_Games`, `Year`) naturally get more split opportunities, and older catalog entries suffer survivorship bias toward famous titles.

---

## Dependencies & Data Access

- **Dependencies:** See [`requirements.txt`](requirements.txt) (`numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `requests`).
- **Dataset:** Public `vgsales.csv` (16,598 rows), downloaded and MD5-verified automatically inside the notebook from Zenodo / GitHub.
