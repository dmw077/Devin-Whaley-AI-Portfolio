# ITAI 2377 — Data Science for AI and Robotics

**Institution:** Houston City College  
**Student:** Devin Whaley  
**Term:** Fall 2026

This directory holds my coursework for **ITAI 2377**, ordered from the capstone implementation back through the foundational labs that built up to it.

## Learning Progression

1. **[06 — AI Data Types Exploration (Lab 02)](06-AI-Data-Types-Exploration/)** — Audited real tabular, image, and text datasets (UCI Online Retail, CIFAR-10, BBC News) for missing IDs, negative return quantities, class distribution, and file-format quirks before writing any model code.
2. **[05 — Multi-Modal Deep Learning Preprocessing (Lab 04)](05-Multimodal-DL-Preprocessing/)** — Built preprocessing steps across five modalities: image resizing/normalization/augmentation, text tokenization/padding, time-series gap imputation and sliding windows, audio MFCC extraction, and video frame subsampling.
3. **[04 — GloVe vs. BERT News Embeddings (Lab 05)](04-GloVe-vs-BERT-News-Embeddings/)** — Cleaned and deduplicated BBC News articles, measured vocabulary reduction, and compared GloVe word-vector averaging against raw BERT `[CLS]` embeddings with statistical tests and a stop-word ablation.
4. **[03 — Video Game Sales Prediction (Lab 08)](03-Video-Game-Sales-Prediction/)** — Caught and removed target leakage (`Rank`, regional sales), engineered leak-free publisher/platform features, and used 5-fold stratified `GridSearchCV` to handle 12.4% class imbalance.
5. **[02 — CNN Data Pipelines & Drift (Lab 09)](02-CNN-Data-Pipelines-And-Drift/)** — Optimized `tf.data` pipelines (`cache`, `shuffle`, `batch`, `prefetch`), evaluated image augmentation and class weights on `tf_flowers`, measured labeler agreement (Cohen's kappa) and label noise decay, and built an unlabeled brightness drift detector.
6. **[01 — IT Help Desk Troubleshooting Assistant (Final Project)](01-HelpDesk-Troubleshooting-Assistant/)** — Combined every data science lesson from the course into a working retrieval assistant for Tier 1 IT technicians: regex PII redaction, boilerplate cleaning, five domain features, a queue router validated with permutation importance, field-combined `all-MiniLM-L6-v2` retrieval vs. TF-IDF, interactive widget UI, paired bootstrap evaluation, and a 20-failure error analysis.
