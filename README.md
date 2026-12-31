# Session-Aware Regularized Linear Discriminant Projections for Contactless Palmprint Verification Under Identity Isolation

Official reproducibility repository for the manuscript **"Session-Aware Regularized Linear Discriminant Projections for Contactless Palmprint Verification Under Identity Isolation"** (submitted to the _Babylonian Journal of Artificial Intelligence (BJAI)_).

- **Author:** Mohammed Alzayyan ([ORCID: 0009-0007-9613-6883](https://orcid.org/0009-0007-9613-6883))
- **Affiliation:** Department of Computer Engineering, Islamic University of Gaza, Gaza, Palestine

---

## Overview

This repository provides the complete, leakage-free experimental pipeline evaluating **Session-Aware Regularized Linear Discriminant Analysis (SA-LDA)** against classical baselines (**Eigenpalms PCA**, **Global & Spatial Grid LBP**, **Intra-Session & Pooled Regularized LDA**) and deep learning / hybrid benchmarks (**Frozen & Hybrid ResNet-18 / MobileNetV2 + SA-LDA**) on the **Tongji Contactless Palmprint Dataset** (12,000 ROI images; 300 subjects; 600 palms; 2 sessions).

All evaluations follow a strict **5-split person-disjoint protocol** (`150 Fit / 75 Validation / 75 Test` subjects; Splits 1–5 with seeds `[42, 102, 202, 302, 402]`) so that both left and right palms of any individual reside strictly within a single partition.

---

## Repository Structure

    contactless-palmprint-sa-lda/
    ├── README.md
    ├── requirements.txt
    ├── .gitignore
    └── notebooks/
        ├── 01_Classical_SA_LDA_Benchmarks.ipynb   # Stage 1 (CPU): ROI caching, ANOVA proof, classical baselines & ablations
        └── 02_Deep_CNN_Hybrid_Benchmarks.ipynb    # Stage 2 (GPU): Frozen CNN & Hybrid CNN + SA-LDA benchmarks

---

## Dataset Access (Tongji Contactless Palmprint Dataset)

In compliance with the dataset license and biometric privacy guidelines, **raw Tongji palmprint ROI images and intermediate `.npz` cache files are not redistributed in this repository**.

1. Request and download the official **Tongji Contactless Palmprint ROI Dataset** (128×128 grayscale ROIs across Session 1 and Session 2) from the original authors (Zhang et al., _Pattern Recognition_, vol. 69, pp. 199–212, 2017).
2. Place the extracted dataset folder in your local workspace or Google Drive and set `DATA_DIR` in Notebook 01 accordingly.

---

## Execution Order (Reproducibility Pipeline)

1. **Install Dependencies** (or run directly in Google Colab): run `pip install -r requirements.txt`
2. **Run Stage 1 — `notebooks/01_Classical_SA_LDA_Benchmarks.ipynb` (CPU runtime):**
   - Parses the Tongji ROIs and generates `tongji_roi_cache.npz` (`X_s1_u8`, `y_s1`, `p_s1`, `X_s2_u8`, `y_s2`, `p_s2`).
   - Numerically verifies the two-session ANOVA scatter identity ($S_w^{\text{pooled}} = S_w^{\text{intra}} + 0.25\,S_{\text{session}}$).
   - Evaluates classical baselines, 11-point $\lambda$-sweeps ($\lambda \in [0, 20]$), ablations, paired statistical tests, CPU inference latencies, and 300 DPI figures.
3. **Run Stage 2 — `notebooks/02_Deep_CNN_Hybrid_Benchmarks.ipynb` (GPU runtime, e.g., NVIDIA Tesla T4):**
   - Loads `tongji_roi_cache.npz` generated in Stage 1 and automatically verifies exact Split 1 (seed 42) alignment (`2.513%` Pixel Reg-LDA EER, diff $< 10^{-3}\%$).
   - Evaluates frozen ImageNet-pretrained **ResNet-18** (`512-D`) and **MobileNetV2** (`1,280-D`) alongside **Hybrid CNN + Reg-LDA / SA-LDA** (`100-D`), including ANOVA variance shares in deep space, paired significance tests, and CPU/GPU latency profiling.

---

## Key Verified Results (5-Split Person-Disjoint Cross-Session Test)

| Method                                     | Dim ($m$) |   Test EER (%)    |    ROC-AUC (%)     | Mean-Template EER (%) | CPU Extract (ms/img) |
| :----------------------------------------- | :-------: | :---------------: | :----------------: | :-------------------: | :------------------: |
| Spatial Grid LBP (8×8) + Cosine            |   3,776   |   5.065 ± 0.670   |   98.846 ± 0.303   |           —           |        10.044        |
| Eigenpalms PCA + Cosine                    |    500    |  34.799 ± 1.215   |   71.884 ± 1.290   |  34.829 _(Split 1)_   |        0.822         |
| Pixel PCA + Reg-LDA ($\lambda=0$)          |    100    |   2.556 ± 0.575   |   99.702 ± 0.118   |   1.800 _(Split 1)_   |        0.279         |
| **Pixel PCA + SA-LDA ($\lambda^*$)**       |  **100**  | **2.551 ± 0.572** | **99.702 ± 0.118** | **1.834** _(Split 1)_ |      **0.279**       |
| Frozen ResNet-18 + Cosine                  |    512    |  15.764 ± 1.294   |   92.459 ± 1.053   |    11.910 ± 1.500     | 73.307 _(2.71 GPU)_  |
| Hybrid ResNet-18 + Reg-LDA ($\lambda=0$)   |    100    |   7.294 ± 0.517   |   97.983 ± 0.205   |     4.849 ± 0.572     |  73.31 _(2.71 GPU)_  |
| Hybrid ResNet-18 + SA-LDA ($\lambda^*$)    |    100    |   7.305 ± 0.530   |   97.981 ± 0.209   |     4.835 ± 0.587     |  73.31 _(2.71 GPU)_  |
| Frozen MobileNetV2 + Cosine                |   1,280   |  17.604 ± 1.612   |   90.459 ± 1.329   |    13.835 ± 1.621     | 28.010 _(5.98 GPU)_  |
| Hybrid MobileNetV2 + Reg-LDA ($\lambda=0$) |    100    |   7.908 ± 0.452   |   97.693 ± 0.195   |     5.335 ± 0.368     |  28.01 _(5.98 GPU)_  |
| Hybrid MobileNetV2 + SA-LDA ($\lambda^*$)  |    100    |   7.950 ± 0.485   |   97.674 ± 0.204   |     5.397 ± 0.364     |  28.01 _(5.98 GPU)_  |

- **Exact Cross-Space ANOVA Decomposition:** Cross-session mean-shift variance accounts for **51.56%** of $\mathrm{tr}(S_w^{\text{pooled}})$ in aligned Tongji pixel ROIs, **36.93%** in ResNet-18 features, and **36.42%** in MobileNetV2 features, confirming that pooled within-class scatter inherently absorbs cross-session drift across both pixel and deep embedding spaces.

---

## Verified Software Environment

- **Stage 1 (Classical):** Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, scikit-learn 1.6.1, scikit-image 0.25.2, OpenCV 5.1.0, pandas 2.2.3, Matplotlib 3.10.0 (CPU runtime)
- **Stage 2 (Deep/Hybrid):** Python 3.13.18, PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130, NVIDIA Tesla T4 GPU

---

## License & Citation

Source code is released for academic research and reproducibility purposes. If you use this code or experimental protocol, please cite the accompanying manuscript upon publication.
