# DeepSonar - RF Signal Detection in the 7 GHz Band

**SpectrumX Data Analysis Competition (SpX-DAC) | UPRM Team**

A DSP-based signal detection pipeline for identifying 5G-like transmissions in raw IQ data from the Very Large Array (VLA) radio telescope. Achieved **0.87 accuracy** on the competition platform.

## Overview

This system detects active user transmissions from 1-second complex baseband IQ recordings (10M samples at 100 MHz sampling rate, ~7 GHz center frequency). It uses handcrafted signal processing features and a gradient-boosted tree ensemble -- no deep learning required.

**Pipeline:**

```
Raw IQ File (.npy, 10M complex samples)
       |
       v
  Feature Extraction (38 DSP features)
       |
       v
  Auto-Prune (drop zero-importance -> 19 features)
       |
       v
  StandardScaler (zero-mean, unit-variance)
       |
       v
  5-Model XGBoost Ensemble (average probabilities)
       |
       v
  Youden-J Threshold (0.4408) -> Signal (1) or Noise (0)
```

## Features

38 features are extracted across 8 categories. Automatic importance-based pruning keeps 19:

| Category | Features | Key Idea |
|:---|:---|:---|
| **Spectral Shape** | spectral_flatness, spectral_entropy, spectral_bandwidth, spectral_edge_density, psd_skewness | How the power spectrum deviates from flat white noise |
| **Peak Detection** | peak_to_mean_ratio, subband_energy_max_ratio, spectral_peak_sharpness | Narrowband energy concentration above noise floor |
| **Cyclostationary** | autocorrelation_peak, cyclic_autocorrelation_score | OFDM cyclic prefix periodicity via FFT-based autocorrelation |
| **Eigenvalue (MME)** | eigenvalue_ratio_mme (ws=128), eigenvalue_ratio_mme_mid (ws=512) | Max/min eigenvalue ratio of sample covariance matrix |
| **Hi-Res PSD** | hires_spectral_flatness, hires_spectral_entropy | Welch PSD at 4096-bin resolution (24.4 kHz/bin) |
| **Temporal Coherence** | psd_similarity_mean, psd_similarity_min | Cosine similarity of PSD across time chunks |
| **Temporal** | temporal_energy_variance | Energy consistency across 16 time chunks |
| **Statistical** | energy, zero_crossing_rate | Basic signal statistics |

Top 3 features by importance: **spectral_edge_density (30.5%)**, **spectral_bandwidth (23.0%)**, **spectral_flatness (11.8%)** -- all spectral shape measures that quantify deviation from white noise.

## Usage

### Inference
```python
from main import evaluate

result = evaluate("path/to/iq_file.npy")  # returns 0 (noise) or 1 (signal)
```

Input: `.npy` file containing a complex64/complex128 array of shape `(10000000,)`.

### Training (requires labeled IQ dataset)
```bash
# 1. Extract features from all labeled IQ files
cd src && python training.py

# 2. Train ensemble, prune features, compute threshold
python phase2_hybrid_stack.py

# 3. Validate
cd .. && python comprehensive_eval.py
```

## Project Structure

```
main.py                          # Self-contained inference entry point (423 lines)
user_reqs.txt                    # Python dependencies

src/
  features.py                    # 38 DSP feature function definitions
  training.py                    # Feature extraction -> features.csv
  phase2_hybrid_stack.py         # Ensemble training + threshold calibration

comprehensive_eval.py            # 3-part evaluation (sim + error analysis + hold-out)
validate_multiseed.py            # Multi-seed stability validation
build_submission.py              # Package submission zip
```

## Model Configuration

| Parameter | Value |
|:---|:---|
| Classifier | XGBoost (gradient-boosted trees) |
| Ensemble | 5 models, seeds [42, 123, 777, 2024, 999] |
| Trees per model | 300, max_depth=3 |
| Learning rate | 0.05 |
| Regularization | L1=0.1, L2=1.0, min_child_weight=5 |
| Class balancing | scale_pos_weight=0.5 |
| Threshold | 0.4408 (Youden-J statistic, no manual bias) |

## Results

| Metric | Value |
|:---|:---|
| **Platform Accuracy** | **0.87** |
| True Positive Rate | 0.80 |
| False Positive Rate | 0.06 |
| OOF ROC AUC (training) | 0.983 |
| Hold-out Accuracy (5 splits) | 0.913 +/- 0.016 |
| Inference Time | ~6-8 seconds per sample (CPU) |

## Requirements

```
Python >= 3.10
numpy
scipy
scikit-learn
joblib
xgboost
```

```bash
pip install numpy scipy scikit-learn joblib xgboost
```

## Design Decisions

1. **No deep learning.** A CNN was tested but contributed only 1.3% feature importance on 240 training samples. Removed in favor of pure DSP features.

2. **Automatic feature pruning.** XGBoost identifies zero-importance features and drops them (38 to 19). This prevents overfitting -- versions with 29+ features degraded to 0.84 accuracy on the platform.

3. **Multi-resolution analysis.** Two Welch PSD resolutions (1024 and 4096 bins) and two eigenvalue window sizes (128 and 512) capture both broadband and narrowband signals.

4. **Pure Youden-J threshold.** Manual threshold biasing was tested and consistently hurt performance. The optimal operating point for the balanced 50/50 test set is the unbiased Youden-J statistic.

