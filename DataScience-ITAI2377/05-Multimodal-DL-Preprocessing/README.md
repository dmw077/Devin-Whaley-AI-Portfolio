# Multi-Modal Deep Learning Data Preprocessing (Lab 04)

**Author:** Devin Whaley — ITAI 2377, Houston City College  
**Source Code:** [L04_Devin_Whaley_ITAI_2377v2.ipynb](L04_Devin_Whaley_ITAI_2377v2.ipynb)  
**Colab Version:** [Open in Google Colab](https://colab.research.google.com/drive/1_Tg5Zi2YbYNdLxbnhfrtNWXmzutvdHfj)

---

## Problem Statement

Deep learning models consume tensors of fixed shape and consistent numerical scale, but raw data arrives in wildly different formats. This lab implements reusable preprocessing pipelines across **five distinct modalities**—images, text, time series, audio, and video—with deterministic fallbacks so every section runs cleanly in Google Colab.

---

## Approach & Methodology

1. **Image Preprocessing (CIFAR-10 / repo images):** Standardized resolution to `64x64`, normalized pixel intensities from `[0, 255]` to `[0.0, 1.0]`, and applied geometric augmentation (`rotation_range=20`, shifts, horizontal flip, zoom via Keras `ImageDataGenerator`).
2. **Text Preprocessing (BBC News):** Lowercased and cleaned punctuation, tokenized with NLTK, removed stop words, lemmatized with `WordNetLemmatizer`, converted words to integer sequences with Keras `Tokenizer`, and padded to fixed sequence length with `pad_sequences`.
3. **Time Series Preprocessing (200-step noisy sensor signal):** Handled missing timestamps via linear interpolation (vs. backward fill), smoothed noise with rolling averages, scaled with `MinMaxScaler`, added lag features (`Lag_1`), and shaped 10-step sliding windows `(190, 10, 1)` for sequence models.
4. **Audio Preprocessing:** Generated a multi-frequency synthetic signal, extracted time-frequency spectrograms (`scipy.signal.spectrogram`) and 20 MFCC features (`librosa`), and standardized them to zero mean / unit variance.
5. **Video Preprocessing:** Created a synthetic OpenCV video clip (`cv2.VideoWriter`), subsampled frames to reduce redundant temporal data, resized frames, and normalized color/grayscale tensors for 3D-CNN or frame-sequence input.

---

## Results & Learning Outcomes

- Produced clean, shape-verified tensors across all five modalities alongside before/after visual comparisons.
- Reinforced why preprocessing must match the downstream model and preserve task-critical structure (for example, keeping temporal order in time-series splits instead of random shuffling, and avoiding label-breaking augmentations).

---

## Dependencies & Data Access

- **Dependencies:** See [`requirements.txt`](requirements.txt) (`tensorflow`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `nltk`, `Pillow`, `librosa`, `opencv-python`).
- **Datasets:** Clones `https://github.com/patitimoner/itai2377-datasets.git` automatically and falls back cleanly to Keras CIFAR-10 and seeded synthetic time-series/audio/video signals.
