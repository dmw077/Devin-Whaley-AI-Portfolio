# Text Preprocessing & Word Embeddings: GloVe vs. BERT (Lab 05)

**Author:** Devin Whaley — ITAI 2377, Houston City College  
**Source Code:** [L05_Notebook_DevinWhaley_ITAI2377.ipynb](L05_Notebook_DevinWhaley_ITAI2377.ipynb)  
**Colab Version:** [Open in Google Colab](https://colab.research.google.com/drive/1r7ZyV0VyP_N_xpeuhmnk06cS9ynu6S0G)

---

## Problem Statement

Dense text embeddings power semantic search and RAG systems, but preprocessing choices and pooling strategies can matter more than model size. This project builds a clean NLP preprocessing pipeline for the BBC News corpus and runs a controlled comparison between static averaged **GloVe** embeddings (`glove-wiki-gigaword-100`) and contextual **BERT** (`bert-base-uncased` `[CLS]`) embeddings, plus a stop-word removal ablation.

---

## Approach & Methodology

1. **Robust File Parsing & Exploration:** Fixed delimiter/encoding issues in `bbc-news-data.csv` (UTF-8 with `£` signs, tab-separated with quoted commas) to recover all **2,225 articles** across 5 balanced news categories (`sport` 511, `business` 510, `politics` 417, `tech` 401, `entertainment` 386). Removed **91 exact duplicate articles** (`2,134` unique remain).
2. **Text Cleaning & Tokenization:** Lowercased text, stripped URLs/emails/special characters, tokenized with NLTK `word_tokenize`, removed English stop words, and applied `WordNetLemmatizer`.
3. **Balanced Sampling Fix:** Replaced the starter's `df.head(100)` (which only pulled `business` articles because the CSV is sorted by category) with a stratified sample of **20 articles per category (100 total, 950 same-category pairs vs. 4,000 cross-category pairs)**.
4. **Embedding & Cosine Similarity Evaluation:** Compared averaged 100-d GloVe vectors (`99.3%` token coverage) against 768-d `bert-base-uncased` `[CLS]` vectors using manual L2 normalization and dot-product cosine similarity (verified with `np.allclose` against `sklearn.metrics.pairwise.cosine_similarity`). Scored separation gap, Cohen's *d*, Welch's *t*-test, Mann-Whitney *U*, Silhouette score, nearest-neighbor accuracy, and Pair AUC.
5. **Stop-Word Ablation:** Rebuilt GloVe document vectors on the exact same 100 articles with stop words kept to measure preprocessing impact directly.

---

## Results & Evaluation

- **Vocabulary Compression:** Unique words dropped from **63,876 → 25,270** (-60.4%), and mean article length dropped from **379 → 214 tokens**.

| Metric (Balanced 100-Article BBC Sample) | GloVe (`100d`, stop words removed) | BERT (`bert-base-uncased` `[CLS]`) | GloVe (stop words kept — ablation) |
|---|---:|---:|---:|
| Separation gap (same − diff) | 0.066 | 0.067 | 0.020 |
| **Cohen's *d*** | **1.28** | 1.10 | — |
| **Silhouette score** | **0.289** | 0.136 | — |
| **Nearest-neighbor accuracy** | **95.0%** | 89.0% | 92.0% |
| **Pair AUC** | **0.848** | 0.789 | — |
| Mean inter-article similarity | 0.861 | 0.716 | 0.956 |

*(Both GloVe and BERT separated same- vs. different-category pairs with Mann-Whitney $p < 10^{-150}$.)*

---

## Learning Outcomes

- **Larger models don't automatically win out of the box:** Raw BERT `[CLS]` lost to averaged GloVe on every spread-aware metric because `[CLS]` was pretrained for next-sentence prediction (not whole-document similarity) and BERT truncated ~40 of the 100 long news articles at 512 tokens. That directly motivated using a sentence-similarity-trained model (`all-MiniLM-L6-v2`) in my ITAI 2377 capstone.
- **Stop words crush vector contrast:** Keeping common filler words (`the`, `said`, `to`) pulled every GloVe article average together (`0.861 → 0.956` mean similarity) and shrank the same-vs-different gap by two-thirds (`0.066 → 0.020`).
- **Audit preprocessing for bias:** Stripping non-`a-z` characters drops accented letters from non-English names (e.g. `José -> jos`), and lowercasing collapses acronyms like `US` into the pronoun `us`.

---

## Dependencies & Data Access

- **Dependencies:** See [`requirements.txt`](requirements.txt) (`pandas`, `numpy`, `scipy`, `scikit-learn`, `nltk`, `gensim`, `transformers`, `torch`, `matplotlib`, `seaborn`).
- **Dataset:** BBC News corpus (`bbc-news-data.csv`), cloned automatically in the notebook from `https://github.com/patitimoner/itai2377-datasets.git`.
