# Hybrid Fuzzy–Deep Learning Demo on the CWRU Bearing Dataset

This repository delivers a reproducible mini-study that contrasts three modelling styles for vibration-based fault diagnosis:

- a **baseline 1D CNN**,
- a **fuzzy-augmented CNN** that adds a differentiable `FuzzyMembership` layer ahead of the convolutional stack,
- a **Sugeno-type ANFIS** trained on interpretable statistical features.

The scripts run on CPU-only laptops or Google Colab and emphasise the trade-off between classification accuracy and interpretability.

---

## Project Overview

1. `prepare_data.py` loads the CWRU drive-end accelerometer signals, creates overlapping windows, normalises each window, and saves train/val/test NumPy arrays.
2. `train_baseline_cnn.py` and `train_fuzzy_dnn.py` train two deep models that differ only in the presence of the fuzzy layer.
3. `train_anfis.py` extracts four statistical features per segment and trains a lightweight fuzzy rule-based classifier.
4. `evaluate_models.py` reloads saved weights, recomputes metrics/confusion matrices, and refreshes summaries/plots.
5. `demo.ipynb` strings every step together for notebook-driven experimentation.

Artifacts live under:
- `data/processed/` – cached arrays, metadata, and ANFIS feature NPZ.
- `models/` – saved weights (`baseline`, `fuzzy`, `anfis`).
- `plots/` – training curves, confusion matrices, fuzzy membership plots.
- `results/` – metrics JSON, rule dumps, and `results_summary.csv`.

---

## Dataset and Data Preparation

### Raw data
- Case Western Reserve University (CWRU) bearing dataset, 12 kHz drive-end accelerometer signals.
- Four health states: normal, inner race fault, outer race fault, ball fault.
- Repository already contains `CWRU-dataset/` obtained from the official distribution.
- Original dataset reference: [s-whynot/CWRU-dataset](https://github.com/s-whynot/CWRU-dataset), which mirrors the Case Western Reserve University Bearing Fault collection.

### Segmentation pipeline (`prepare_data.py`)
- Window length: 1,024 samples (≈0.085 s).
- Overlap: 50 % (stride = 512 samples).
- Each window is standardised (mean 0, std 1).
- Labels inherited from directory structure.
- Optional dtype selection (`float32` default).

### Train / validation / test split
- Random shuffle at the **segment level** with seed 42. Ratios: 70 % train, 15 % validation, 15 % test.
- Splitting after overlapping windows means near-duplicate windows from the same original signal may end up in different splits. This makes the task easier and explains the perfect CNN scores (see critical notes below). For stricter generalisation, re-split by source file or operating condition.

The script serialises the arrays (`X_train.npy`, `y_train.npy`, etc.) and a metadata file capturing the window configuration, counts, and class mapping.

---

## Feature Engineering for ANFIS

`train_anfis.py` requests raw, unnormalised windows from the loader and computes four descriptive statistics per segment:

| Feature | Description |
|---------|-------------|
| RMS | Root mean square, energy indicator |
| Kurtosis | Fisher kurtosis (bias corrected) |
| Skewness | Symmetry measure |
| Crest factor | Max absolute amplitude divided by RMS |

The features are standardised with `StandardScaler` (fit on the training subset) and cached in `data/processed/anfis_features.npz` together with the train/val/test indices, so ANFIS training is fast and reproducible.

---

## Model Architectures

### Baseline 1D CNN
- Input: `(1024, 1)` window.
- Convolutional stack: `Conv1D` layers with filters `[64, 128, 256, 256]` and kernels `[7, 5, 3, 3]`.
- Batch normalisation after every convolution.
- Max pooling after the first three layers, global average pooling after the last layer.
- Dropout `p=0.4` before the dense output layer.
- Output: dense softmax (four classes).

### Fuzzy-augmented CNN
- Prepends a custom `FuzzyMembership` layer that learns 4 Gaussian membership functions per channel (trainable mean and sigma via softplus).
- The memberships are concatenated back to the original signal, effectively increasing the channel count before the shared convolutional stack.
- All other hyperparameters match the baseline so the comparison isolates the fuzzy feature augmentation.

### ANFIS classifier
- `AnfisLayer` implements a Sugeno-type system with Gaussian memberships (two per feature) and linear consequents.
- Total rules: `2^4 = 16`.
- Outputs a softmax over the four classes after aggregating rule consequents.
- Provides helpers to plot memberships (`plots/anfis_memberships_*.png`) and export rule parameters (`results/anfis_rules.json`).

---

## Training Procedure

| Script | Optimiser | Epoch cap | Early stopping | Batch size | Notes |
|--------|-----------|-----------|----------------|------------|-------|
| `train_baseline_cnn.py` | Adam (lr 1e-3) | 40 | Patience 6 on `val_accuracy`, restore best weights | 128 | Dropout 0.4 after conv stack |
| `train_fuzzy_dnn.py` | Adam (lr 1e-3) | 40 | Patience 6 | 128 | `--num-memberships 4`, same conv backbone |
| `train_anfis.py` | Adam (lr 5e-3) | 30 | Patience 10 | 256 | Uses statistical features, saves rule params |

All scripts support CLI flags for seeds, epochs, batch size, filters, membership count, and output directories. Randomness is controlled via `utils.data.set_global_determinism`.

---

## Experimental Results (drive-end 12 kHz split)

`results/results_summary.csv` consolidates the latest runs:

| Model | Test accuracy | Macro F1 | Configuration notes | Interpretability | Comments |
|-------|---------------|----------|---------------------|------------------|----------|
| Baseline CNN | **1.0000** | **1.0000** | `filters=64,128,256,256`, dropout 0.4, 40 epochs | Low – inspect conv filters or use post-hoc explainers | Perfect score on this split. Strong accuracy but little inherent transparency. |
| Fuzzy CNN | **1.0000** | **1.0000** | Same conv stack, `num_memberships=4` | Medium – membership curves exported to `plots/fuzzy_memberships_channel0.png` | Matches baseline while exposing interpretable fuzzy sets; adds parameters and training cost. |
| ANFIS | 0.8701 | 0.8771 | 2 Gaussian memberships/feature, 30 epochs | High – rules in `results/anfis_rules.json`, membership plots in `plots/anfis_memberships_*.png` | Lower accuracy (limited feature set) but offers inspectable rules and lightweight deployment. |

**Interpreting the perfect CNN numbers:** the segment-level random split leaks near-duplicate windows across train/val/test. This is acceptable for a reproducible demo but likely overestimates performance in real deployments. To stress-test generalisation, split by entire recordings or operating conditions, reduce overlap, add noise, or evaluate on fan-end signals.

---

## Critical Observations & What Could Be Better

- **Data leakage risk:** Overlapping windows from the same physical run appear in multiple splits. A file-level or load-level split would be more realistic.
- **No augmentation:** The models never see noisy or shifted signals. Adding speed/load variations or synthetic noise would probe robustness.
- **Fuzzy layer regularisation:** Membership functions are free-form; enforcing monotonic ordering or penalising excessive overlap could improve interpretability consistency.
- **Limited ANFIS feature space:** Four statistics are intentionally simple but miss spectral cues. Adding FFT or wavelet features could bridge the accuracy gap without losing interpretability.
- **CNN explainability:** The baseline remains a black box. Integrating Grad-CAM, SHAP, or saliency methods would round out the comparison.
- **Cross-domain validation:** The study currently targets one subset (12 kHz drive-end). Testing on fan-end or 48 kHz data would indicate transferability.

---

## How to Reproduce Everything

```sh
# 1. Prepare data
python prepare_data.py --dataset-root CWRU-dataset --output-dir data/processed --window-size 1024 --overlap 0.5 --seed 42

# 2. Train baseline CNN
python train_baseline_cnn.py --data-dir data/processed --model-dir models/baseline --plots-dir plots --results-dir results --epochs 40 --filters 64 128 256 256 --dropout 0.4

# 3. Train fuzzy CNN
python train_fuzzy_dnn.py --data-dir data/processed --model-dir models/fuzzy --plots-dir plots --results-dir results --epochs 40 --filters 64 128 256 256 --dropout 0.4 --num-memberships 4

# 4. Train ANFIS
python train_anfis.py --dataset-root CWRU-dataset --processed-dir data/processed --model-dir models/anfis --plots-dir plots --results-dir results --epochs 30 --num-memberships 2

# 5. Aggregate evaluation
python evaluate_models.py --data-dir data/processed --results-dir results --plots-dir plots --baseline-model-dir models/baseline --fuzzy-model-dir models/fuzzy --anfis-model-dir models/anfis --anfis-features data/processed/anfis_features.npz
```

Alternatively, open `demo.ipynb` and run all cells (ideal for Colab).

---

## Repository Layout

- `prepare_data.py` – segmentation, normalisation, caching.
- `train_baseline_cnn.py` – baseline CNN training.
- `train_fuzzy_dnn.py` – fuzzy-augmented CNN training.
- `train_anfis.py` – ANFIS feature extraction and training.
- `evaluate_models.py` – unified evaluation, comparisons, and plots.
- `utils/` – shared data utilities, model builders, fuzzy/ANFIS layers, plotting helpers.
- `results/` – metrics JSON (`baseline_metrics.json`, `fuzzy_metrics.json`, `evaluation_summary.json`, etc.), rule dumps, CSV summary.
- `plots/` – training curves, confusion matrices, membership visualisations.
- `models/` – trained weights.
- `demo.ipynb` – notebook version of the workflow.

---

## Environment Setup

```sh
python -m venv venv
.\venv\Scripts\activate      # Windows
# source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

Key packages: `tensorflow`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`.

---

## Reproducibility Notes

- `set_global_determinism` seeds `random`, NumPy, and TensorFlow for every script.
- Intermediate artifacts (`.npy`, `.npz`, `.json`) mean you rarely need to touch the original MAT files again.
- Training histories (`*_history.json`) capture per-epoch metrics; confusion matrices and membership plots are regenerated on demand.
- `results/results_summary.csv` now tracks accuracy, macro F1, configuration details, and a qualitative interpretability tag for each model.

---

## Suggested Extensions

- Explore grouped splits or k-fold cross-validation by recording session.
- Experiment with fewer/more fuzzy memberships or initialising them from k-means centroids.
- Incorporate spectral or wavelet statistics into the ANFIS feature set.
- Add model-agnostic explainers (SHAP, LIME) to quantify CNN feature importance.
- Deploy the trained models on embedded hardware or convert them to TensorFlow Lite to compare runtime implications.

Feedback and contributions are welcome—feel free to adapt the scripts to your own predictive maintenance experiments!

---

_Transparency note: AI-assisted tooling (including large language models) was employed to accelerate code authoring and documentation for this project._

