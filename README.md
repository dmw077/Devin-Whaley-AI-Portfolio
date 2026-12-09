# Devin Whaley — Applied AI Portfolio

**Program:** Applied AI and Robotics — Houston City College  
**Certifications:** CompTIA Security+  
**Focus:** Practical data science, NLP retrieval systems, and IT support automation  
**Contact:** [w215591827@student.hccs.edu](mailto:w215591827@student.hccs.edu) | [GitHub (@dmw077)](https://github.com/dmw077)

This repository holds my code, notebooks, data pipelines, and evaluation results from **ITAI 2377: Data Science for AI and Robotics** at Houston City College. Every project folder contains the runnable Python/Jupyter source code, measured results from Google Colab runs, dependencies, and data access instructions.

> **Portfolio Presentation:** [Pf_Devin_Whaley_ITAI2377.pdf](Presentation/Pf_Devin_Whaley_ITAI2377.pdf) ([editable PowerPoint](Presentation/Pf_Devin_Whaley_ITAI2377.pptx))

---

## Featured Projects

| # | Project | Core Techniques | Key Measured Result | Links |
|---|---|---|---|---|
| 1 | **[IT Help Desk Troubleshooting Assistant](DataScience-ITAI2377/01-HelpDesk-Troubleshooting-Assistant/)** *(Flagship Capstone)* | PII redaction, text cleaning, `all-MiniLM-L6-v2` embeddings vs. TF-IDF, fixed keyword re-rank, logistic regression queue router, paired bootstrap CIs | **R@1 0.933 / R@3 1.000** on 30 low-overlap Tier 1 queries (vs. 0.733 TF-IDF); **60/60** PII masked, **0.0%** false positives; **17.2 ms** CPU latency | [Project](DataScience-ITAI2377/01-HelpDesk-Troubleshooting-Assistant/) · [Notebook](DataScience-ITAI2377/01-HelpDesk-Troubleshooting-Assistant/HelpDesk_Assistant_Devin_Whaley_ITAI2377.ipynb) · [Colab](https://colab.research.google.com/drive/1w2-ib4tKsI4RKU6HpPy84M_2Qutf6mIY?usp=sharing) |
| 2 | **[CNN Data Pipelines, Label Noise & Drift](DataScience-ITAI2377/02-CNN-Data-Pipelines-And-Drift/)** *(Lab 09)* | `tf.data` cache/shuffle/prefetch, image augmentation, class weights, text masking & chunking, Cohen's kappa, brightness drift alerts | **7.2x** faster epoch passes (`1.29s -> 0.18s`); augmentation closed overfitting gap (`+0.02 -> 0.00`); unlabeled monitor flagged **-36.9 pp** drift drop | [Project](DataScience-ITAI2377/02-CNN-Data-Pipelines-And-Drift/) · [Notebook](DataScience-ITAI2377/02-CNN-Data-Pipelines-And-Drift/L09_Devin_Whaley_ITAI_2377.ipynb) |
| 3 | **[Video Game Sales Prediction](DataScience-ITAI2377/03-Video-Game-Sales-Prediction/)** *(Lab 08)* | Target-leakage audit, per-platform imputation, leak-free feature engineering, stratified 5-fold CV, 1,920-fit `GridSearchCV` | Recall jumped **0.341 -> 0.732** and ROC-AUC **0.701 -> 0.806** (+0.105) on 12.4% imbalanced hits while cutting leaves from 2,198 to 550 | [Project](DataScience-ITAI2377/03-Video-Game-Sales-Prediction/) · [Notebook](DataScience-ITAI2377/03-Video-Game-Sales-Prediction/L08_Notebook_DevinWhaley_ITAI2377.ipynb) |
| 4 | **[GloVe vs. BERT News Embeddings](DataScience-ITAI2377/04-GloVe-vs-BERT-News-Embeddings/)** *(Lab 05)* | Custom CSV/TSV parsing, NLTK cleaning & lemmatization, GloVe (`100d`) vs. BERT `[CLS]` (`768d`), L2 cosine similarity, stop-word ablation | Vocab cut **63,876 -> 25,270**; GloVe beat un-finetuned BERT `[CLS]` (Cohen's *d* **1.28 vs. 1.10**, NN Acc **95% vs. 89%**, AUC **0.848 vs. 0.789**) | [Project](DataScience-ITAI2377/04-GloVe-vs-BERT-News-Embeddings/) · [Notebook](DataScience-ITAI2377/04-GloVe-vs-BERT-News-Embeddings/L05_Notebook_DevinWhaley_ITAI2377.ipynb) |
| 5 | **[Multi-Modal Deep Learning Preprocessing](DataScience-ITAI2377/05-Multimodal-DL-Preprocessing/)** *(Lab 04)* | Image resizing/augmentation, NLP tokenization/padding, sensor interpolation & sliding windows, MFCC audio features, video frame subsampling | End-to-end preprocessing across **5 data modalities** (image, text, time series, audio, video) with reproducible fallbacks | [Project](DataScience-ITAI2377/05-Multimodal-DL-Preprocessing/) · [Notebook](DataScience-ITAI2377/05-Multimodal-DL-Preprocessing/L04_Devin_Whaley_ITAI_2377v2.ipynb) |
| 6 | **[AI Data Types Exploration](DataScience-ITAI2377/06-AI-Data-Types-Exploration/)** *(Lab 02)* | Tabular quality audit (UCI Online Retail), CIFAR-10 stratified sampling (TensorFlow + PyTorch), BBC News text statistics | Identified **25%** missing `CustomerID` rows, return-quantity anomalies, and November sales peaks before modeling | [Project](DataScience-ITAI2377/06-AI-Data-Types-Exploration/) · [Notebook](DataScience-ITAI2377/06-AI-Data-Types-Exploration/L02_Devin_Whaley_ITAI_2377.ipynb) |

---

## Skills & Technologies

- **Languages & Core Data Stack:** Python, pandas, NumPy, SciPy, regex (`re`), SQL/tabular profiling
- **Machine Learning & Evaluation:** scikit-learn (`TfidfVectorizer`, `DecisionTreeClassifier`, `LogisticRegression`, `GridSearchCV`, `StratifiedKFold`, `permutation_importance`, ROC-AUC, precision/recall/F1, Recall@k, MRR@10, paired bootstrap CIs, Cohen's kappa)
- **NLP & Embeddings:** Sentence-Transformers (`all-MiniLM-L6-v2`), Hugging Face `transformers` & `datasets`, BERT, GloVe (`gensim`), NLTK
- **Deep Learning & Data Pipelines:** TensorFlow / Keras (`tf.data` caching/prefetching, CNNs, `TextVectorization`, image augmentation), PyTorch / TorchVision
- **Visualization & Interfaces:** Matplotlib, Seaborn, `ipywidgets`, Google Colab (CPU & T4 GPU)
- **Domain & Security Practices:** ITIL triage & KCS troubleshooting workflows, regex PII redaction with false-positive testing, leakage-free train/test splits, post-deployment drift monitoring

---

## Course Included

- **[DataScience-ITAI2377/](DataScience-ITAI2377/)** — *ITAI 2377: Data Science for AI and Robotics* (Houston City College). Covers structured and unstructured data quality, multimodal preprocessing, dense vs. sparse text representations, imbalanced classification, neural network input pipelines, data drift, and building an end-to-end domain-specific AI assistant.

---

## Repository Layout

```text
Devin-Whaley-AI-Portfolio/
├── README.md
├── requirements.txt
├── Presentation/
│   ├── Pf_Devin_Whaley_ITAI2377.pdf
│   └── Pf_Devin_Whaley_ITAI2377.pptx
└── DataScience-ITAI2377/
    ├── README.md
    ├── 01-HelpDesk-Troubleshooting-Assistant/
    ├── 02-CNN-Data-Pipelines-And-Drift/
    ├── 03-Video-Game-Sales-Prediction/
    ├── 04-GloVe-vs-BERT-News-Embeddings/
    ├── 05-Multimodal-DL-Preprocessing/
    └── 06-AI-Data-Types-Exploration/
```

---

## Quick Start

All notebooks run in **Google Colab** (free tier) with no paid API keys or Kaggle logins required. To run locally:

```bash
git clone https://github.com/dmw077/Devin-Whaley-AI-Portfolio.git
cd Devin-Whaley-AI-Portfolio
pip install -r requirements.txt
```

Each project folder also includes its own minimal `requirements.txt` and dataset instructions.

---

## Contact

- **Devin Whaley** — Applied AI and Robotics, Houston City College
- **Email:** [w215591827@student.hccs.edu](mailto:w215591827@student.hccs.edu)
- **GitHub:** [https://github.com/dmw077](https://github.com/dmw077)
