# Optimizing Data Pipelines for CNNs, Label Noise & Drift (Lab 09)

**Author:** Devin Whaley — ITAI 2377, Houston City College  
**Source Code:** [L09_Devin_Whaley_ITAI_2377.ipynb](L09_Devin_Whaley_ITAI_2377.ipynb) *(executed notebook with full outputs & figures)*

---

## Problem Statement

Training accuracy depends as much on the data pipeline as on the neural network architecture. Slow disk loading bottlenecks training across epochs, unaugmented models overfit small image datasets, imbalanced classes hide behind overall accuracy, unmasked text padding leaks length signals, noisy labels silently degrade generalization, and post-deployment input drift breaks models without throwing an error.

This project implements and benchmarks each of those data-engineering controls in TensorFlow and scikit-learn.

---

## Approach & Methodology

1. **Three-Way Split (`tf_flowers`):** Split 3,670 variable-size flower photos across 5 classes (`dandelion`, `daisy`, `tulips`, `sunflowers`, `roses`) into 70% train (2,569), 15% validation (551), and 15% held-out test (550).
2. **Optimized `tf.data` Pipeline:** Resized to `96x96`, scaled to `[0, 1]`, and applied `.cache().shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)`, timing two full passes against a naive pipeline.
3. **Image Augmentation & CNN Evaluation:** Trained a 15-epoch CNN with and without random horizontal flips, rotations, zoom, and brightness/contrast jitter, then analyzed per-class errors via a confusion matrix and computed balanced inverse-frequency class weights (`compute_class_weight`).
4. **Text Pipeline for Neural Networks:** Built `TextVectorization` with explicit padding masks (`0` = pad, `1` = `[UNK]`) and overlapping document chunking.
5. **Labeler Agreement & Noise Curve:** Measured inter-annotator agreement with Cohen's kappa vs. raw agreement and tested clean-test accuracy across `0%`, `10%`, `30%`, `50%`, `70%`, and `85%` label corruption on handwritten digits.
6. **Unlabeled Data Drift Monitoring:** Evaluated the trained CNN on darkened test images and built a mean-brightness shift detector that alerts without waiting for ground-truth labels.

---

## Results & Evaluation

| Experiment | Metric / Comparison | Measured Result |
|---|---|---|
| `tf.data` pipeline speed | Pass 2 epoch time (Naive vs. Optimized) | `1.29s` → **`0.18s` (7.2× faster)** after caching (`2.61s` cache fill on pass 1) |
| Image augmentation (15 epochs) | Train vs. Val accuracy gap | No aug: `0.66 / 0.64` (`+0.02` gap) → With aug: **`0.66 / 0.66` (`+0.00` gap)** |
| Class weights (`tf_flowers`) | Weight range across 5 classes | `0.80` (`dandelion`, 639 imgs) to `1.15` (`daisy`, 445 imgs) |
| Validation error breakdown | Hardest class pair | `45` confusions between `tulips` and `roses` (26 tulips → roses, 19 roses → tulips) |
| Inter-annotator agreement | Raw agreement vs. Cohen's kappa | `80%` raw agreement → **`0.68` kappa** after chance correction |
| Label noise stress test | Clean test accuracy at `0% -> 50%` noise | `97.04%` (0%) → `94.81%` (10%) → `91.11%` (30%) → `85.74%` (50%), sharp collapse past 70% |
| Post-deployment drift | Accuracy & brightness on darkened photos | Accuracy crashed **`64.73% -> 27.82%`** (-36.9 pp); brightness fell `0.401 -> 0.140` vs. `0.393` train mean (`drift alert: True`) |

![Augmentation Training Curves](results/augmentation_training_curves.png)

![Validation Confusion Matrix](results/validation_confusion_matrix.png)

![Label Noise vs Accuracy](results/label_noise_vs_accuracy.png)

---

## Learning Outcomes

- **Cache once, pay once:** Caching preprocessed tensors slows pass 1 slightly (`2.61s`) but speeds up every later epoch by ~7×—huge over 50–100 epochs.
- **Raw agreement hides imbalance:** On skewed tasks (like 3% defect inspection), two labelers can agree 95% of the time by calling everything normal; Cohen's kappa exposes whether they agree on the rare cases.
- **Monitor inputs when labels lag:** A lighting shift cut test accuracy in half with zero runtime errors, whereas tracking mean brightness caught the drift immediately without needing labels.

---

## Dependencies & Data Access

- **Dependencies:** See [`requirements.txt`](requirements.txt) (`tensorflow`, `tensorflow-datasets`, `scikit-learn`, `numpy`, `matplotlib`, `importlib-resources`).
- **Dataset:** Public `tf_flowers` (~220 MB), downloaded automatically via `tensorflow_datasets.load("tf_flowers")` with no login required.
- **Run:** Open `L09_Devin_Whaley_ITAI_2377.ipynb` in Google Colab (free CPU runtime works in ~5–15 minutes) and select **Runtime → Run all**.
