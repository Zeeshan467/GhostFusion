# GhostFusion: GM-FusionNet for Skin Lesion Classification

A lightweight dual-backbone network that fuses **GhostNet** and **MobileNetV3-Small** features for seven-class dermoscopic skin lesion classification on **ISIC 2018 (Task 3)**. The model is evaluated with a **lesion-level, leakage-controlled protocol** and validated externally on **BCN20000**.

The repository contains one self-contained Kaggle notebook, [`isic2018-bcn20000.ipynb`](isic2018-bcn20000.ipynb). It covers the data audit, training, evaluation, statistics, efficiency measurements and explainability (Grad-CAM, LIME, SHAP).

---

## Highlights

- **GM-FusionNet:** GhostNet-100 (1,280-d) and MobileNetV3-Small (576-d) global features are concatenated into a 1,856-d descriptor and classified by a compact MLP head. The model has 5.78 M parameters and needs 0.39 GFLOPs per image.
- **Lesion-level split without leakage:**
  - Images are grouped by ISIC Archive lesion IDs and merged with perceptual-hash near-duplicates.
  - No lesion group appears in more than one subset.
  - The official ISIC 2018 test set is kept intact.
- **Fair comparison:** three seeds per model, and the same head, protocol and budget for the proposed model, the two single-backbone ablations and an EfficientNet-B0 reference. Paired statistical tests (McNemar and paired *t*-tests with Holm correction) are run on the same test images.
- **External validation:** BCN20000 (11,935 images, 3,453 lesions), with an overlap audit against the training data.
- **Quantified explainability:** deletion/insertion faithfulness, agreement between methods and stability of Grad-CAM (both branches), LIME and SHAP.
- **Reproducibility files:** configuration, package freeze, environment description and SHA-256 checksums of the checkpoints are exported automatically.

---

## Architecture

```mermaid
flowchart LR
    A["Dermoscopic image<br/>224 × 224 × 3"] --> B["GhostNet-100<br/>(ImageNet)"]
    A --> C["MobileNetV3-Small<br/>(ImageNet)"]
    B --> D["Global feature<br/>1,280-d"]
    C --> E["Global feature<br/>576-d"]
    D --> F["Concatenation<br/>1,856-d"]
    E --> F
    F --> G["Linear 1,856 → 512<br/>BatchNorm · ReLU · Dropout 0.3"]
    G --> H["Linear 512 → 7<br/>Softmax"]
    H --> I["MEL · NV · BCC · AKIEC<br/>BKL · DF · VASC"]
```

| Model | Descriptor | Total parameters | Trainable (stage 1) | Trainable (stage 2) |
|---|---:|---:|---:|---:|
| **GM-FusionNet (proposed)** | 1,856 | 5,783,915 | 955,399 | 4,311,243 |
| GhostNet only | 1,280 | 4,561,995 | 660,487 | 3,279,843 |
| MobileNetV3-Small only | 576 | 1,227,047 | 300,039 | 1,036,527 |

---

## Datasets

The notebook reads the following Kaggle datasets. Add them as inputs to the notebook.

| Role | Dataset | Kaggle input path used in the notebook |
|---|---|---|
| Training, validation and official test | ISIC 2018 Task 3 (HAM10000 + official validation/test) | `hitman1309/isic-2018-task-3` |
| Lesion IDs of the training images | HAM10000 metadata | `kmader/skin-cancer-mnist-ham10000` |
| External validation | BCN20000 | `pasutchien/bcn20000` |

- Official sources: [ISIC 2018 challenge data](https://challenge.isic-archive.com/data/#2018) and the [ISIC Archive](https://www.isic-archive.com/).
- Lesion IDs of the official validation and test images are fetched from the ISIC Archive API, so **Internet must be ON**. Without it, the notebook falls back to the pHash-only duplicate check.
- BCN20000 squamous cell carcinoma (SCC, 431 images) is removed because ISIC 2018 has no SCC class. AK is mapped to AKIEC.

### Lesion-level partition

| Class | Train | Validation | Official validation | Official test |
|---|---:|---:|---:|---:|
| MEL | 938 | 158 | 21 | 171 |
| NV | 5,544 | 925 | 122 | 909 |
| BCC | 432 | 79 | 15 | 93 |
| AKIEC | 289 | 37 | 8 | 43 |
| BKL | 944 | 151 | 22 | 217 |
| DF | 102 | 13 | 1 | 44 |
| VASC | 117 | 22 | 3 | 35 |
| **Total images** | **8,366** | **1,385** | **192** | **1,512** |
| Lesion groups | 6,225 | 1,038 | 144 | 1,208 |

**Leakage audit:**
- 533 near-duplicate pairs were found (64-bit pHash, Hamming distance ≤ 4).
- 264 official training images shared a lesion with the official test set and were removed.
- 1 official validation image was removed for the same reason.
- The validation split (15%) is carved from the remaining training data by lesion group and stratified by class.

---

## Training protocol

| Setting | Value |
|---|---|
| Input | 224 × 224, ImageNet normalisation |
| Augmentation (GPU) | Horizontal flip (p = 0.5), vertical flip (p = 0.2), rotation ±20°, brightness/contrast 0.2, saturation 0.15, hue 0.02 |
| Stage 1 | Head only, 10 epochs, AdamW, learning rate 1e-3 |
| Stage 2 | Head + last 4 blocks of each backbone, up to 50 epochs, AdamW, learning rate 1e-5, early stopping (patience 5) |
| Scheduler | ReduceLROnPlateau (factor 0.5, patience 2, minimum 1e-7) |
| Loss | Cross-entropy with label smoothing 0.1 |
| Batch size / weight decay / dropout | 32 / 1e-4 / 0.3 |
| Checkpoint selection | Lowest validation loss (lesion-disjoint validation split) |
| Seeds | 42, 7, 123 |
| Precision | Automatic mixed precision (fp16) |

---

## Results

All values are mean ± SD over three seeds on the **official ISIC 2018 test set (n = 1,512)**, unless stated otherwise.

### Main comparison

| Model | Accuracy (%) | Balanced acc. (%) | Macro-F1 (%) | Weighted F1 (%) | Macro AUC | MCC | ECE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GM-FusionNet** | **79.12 ± 0.60** | **59.14 ± 1.41** | **64.03 ± 1.43** | **77.92 ± 0.67** | **0.9454 ± 0.0019** | **0.6332 ± 0.0109** | 5.87 ± 0.50 |
| GhostNet only | 78.17 ± 1.06 | 55.68 ± 2.04 | 60.49 ± 2.47 | 76.73 ± 1.16 | 0.9403 ± 0.0008 | 0.6149 ± 0.0198 | 7.93 ± 0.36 |
| MobileNetV3-Small only | 76.32 ± 0.72 | 54.13 ± 0.91 | 57.87 ± 1.16 | 74.79 ± 0.82 | 0.9373 ± 0.0015 | 0.5815 ± 0.0133 | 5.18 ± 0.67 |
| EfficientNet-B0 (reference) | 77.16 ± 0.44 | 56.19 ± 1.37 | 60.35 ± 1.25 | 75.85 ± 0.76 | 0.9337 ± 0.0030 | – | 4.36 ± 0.34 |

**Statistical tests (paired *t*-test over seeds, Holm-corrected):**
- **vs EfficientNet-B0:** GM-FusionNet is significantly better in accuracy (p = 0.037), balanced accuracy (p = 0.013), macro-F1 (p = 0.013) and macro AUC (p = 0.037).
- **vs MobileNetV3-Small:** the macro AUC gain is significant (p = 0.016).
- **vs GhostNet only:** GM-FusionNet is better on every metric in at least 2 of 3 seeds, but no difference is significant after correction.

### Per-class sensitivity and F1 (official test)

| Class | n | Sensitivity (%) | F1 (%) |
|---|---:|---:|---:|
| MEL | 171 | 48.15 ± 3.71 | 53.64 ± 1.82 |
| NV | 909 | 95.09 ± 0.50 | 89.34 ± 0.27 |
| BCC | 93 | 69.18 ± 4.35 | 70.93 ± 2.49 |
| AKIEC | 43 | 51.16 ± 0.00 | 54.34 ± 1.18 |
| BKL | 217 | 58.99 ± 0.92 | 64.54 ± 1.42 |
| DF | 44 | 37.12 ± 4.73 | 49.94 ± 5.14 |
| VASC | 35 | 54.29 ± 2.86 | 65.49 ± 1.19 |

### Validation sets

| Set | n | Accuracy (%) | Macro-F1 (%) | Macro AUC |
|---|---:|---:|---:|---:|
| Lesion-disjoint validation (model selection) | 1,385 | 83.44 ± 1.03 | 70.42 ± 2.94 | 0.9560 ± 0.0030 |
| Official validation (held-out) | 192 | 84.55 ± 0.80 | 63.02 ± 3.13 | 0.9621 ± 0.0050 |

### Lesion-grouped 3-fold cross-validation (GM-FusionNet)

| Evaluated on | Accuracy (%) | Balanced acc. (%) | Macro-F1 (%) | Macro AUC |
|---|---:|---:|---:|---:|
| Held-out folds | 80.51 ± 0.51 | 58.91 ± 3.36 | 62.46 ± 3.25 | 0.9423 ± 0.0045 |
| Official test (fold models) | 76.72 ± 0.30 | 53.45 ± 2.37 | 58.01 ± 2.38 | 0.9349 ± 0.0044 |

### External validation on BCN20000 (no fine-tuning)

**Data:** 11,935 images (3,453 lesions), with SCC removed.

**Overlap audit:**
- 0 shared image IDs and 0 shared lesion IDs with the internal data.
- 47 near-duplicates (pHash ≤ 4) were removed.

| Metric | BCN20000 |
|---|---:|
| Accuracy (%) | 48.51 ± 0.82 |
| Balanced accuracy (%) | 31.13 ± 0.50 |
| Macro-F1 (%) | 31.17 ± 1.00 |
| Macro AUC | 0.7857 ± 0.0019 |
| MEL sensitivity (%) | 21.82 ± 3.55 |

The large drop from the internal test set (79.12% → 48.51%) shows a substantial domain shift between HAM10000/ISIC 2018 and BCN20000. External performance should be improved, for example by domain adaptation or multi-source training, before any clinical use.

### Efficiency (Kaggle CPU and NVIDIA T4)

| Model | Params (M) | Weights (MB) | GFLOPs | CPU, 1 thread (ms) | GPU, batch 1 (ms) | GPU, batch 32 (ms/img) | Inference memory, batch 32 (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GM-FusionNet** | 5.784 | 22.4 | 0.391 | 43.2 | 16.6 | 0.93 | 237.0 |
| GhostNet only | 4.562 | 17.7 | 0.281 | 32.3 | 10.9 | 0.69 | 232.3 |
| MobileNetV3-Small only | 1.227 | 4.8 | 0.110 | 11.1 | 5.5 | 0.25 | 85.2 |
| EfficientNet-B0 (reference) | 4.668 | – | 0.770 | 39.1 | 8.3 | – | 988.6 |

The two backbones are complementary:
- When exactly one backbone is right, GM-FusionNet gets 61.3% of those cases correct.
- An oracle that picks the correct backbone each time would reach 84.2% accuracy.
- Yule's Q between the two backbones is 0.919.

### Explainability

Explanations are computed in fp32 on the same preprocessing as the evaluation. The predicted class matched the fp16 evaluation for 100% of the explained images (maximum probability difference 0.026).

| Method | Deletion AUC ↓ | Insertion AUC ↑ | Deletion < random (%) | Insertion > random (%) | Stability (ρ) |
|---|---:|---:|---:|---:|---:|
| Grad-CAM (GhostNet) | 0.487 | 0.633 | 84.8 | 30.3 | 0.517 |
| Grad-CAM (MobileNetV3) | 0.517 | 0.624 | 81.8 | 33.3 | 0.824 |
| Grad-CAM (both branches) | 0.499 | 0.651 | 81.8 | 33.3 | 0.713 |
| LIME | 0.505 | 0.637 | 81.8 | 33.3 | 0.474 |
| SHAP | 0.539 | 0.698 | 84.8 | 97.0 | 0.533 |
| *Random reference* | *0.611* | *0.610* | – | – | – |

Agreement between the explanation methods is low (for example Grad-CAM vs LIME ≈ 0.16–0.20). The maps should therefore be read as aids for inspecting individual decisions, not as proof of lesion-only reasoning.

---

## How to run

1. Open the notebook on [Kaggle](https://www.kaggle.com/) and select **GPU T4** with **Internet ON**.
2. Add the three datasets listed above as inputs.
3. Run all cells in order. The main pipeline took about 171 min on one T4; with the EfficientNet-B0 reference and the extra analysis cells, the full run took about 4 h.
4. All outputs are written to `/kaggle/working/revision/` and packed into `revision_bundle.zip`:
   - `tables/`: all results as CSV (partition, metrics, statistics, per-class clinical indices, efficiency, XAI), plus `leakage_audit.json`
   - `figures/`: learning curves, confusion matrices, ROC curves, calibration, XAI panels
   - `runs/`: per-seed predictions and histories
   - lesion-level split files
   - `config.json`, `requirements_freeze.txt`, `environment.json`, `checkpoints_sha256.csv`

### Main settings (`CELL 1`)

```python
SEEDS = [42, 7, 123]
MODELS = ["fused", "ghost", "mobile"]    # fused = GM-FusionNet
K_FOLDS = 3                              # lesion-grouped CV
VAL_FRAC = 0.15
STAGE1_EP, STAGE2_MAX_EP, PATIENCE = 10, 50, 5
LR1, LR2, LR_MIN = 1e-3, 1e-5, 1e-7
BATCH, IMG, LABEL_SMOOTH, DROPOUT, WD = 32, 224, 0.1, 0.30, 1e-4
PHASH_DIST = 4
```

### Environment

Python 3 · PyTorch 2.10 (CUDA 12.8) · timm 1.0.26 · torchvision · imagehash · grad-cam · lime · shap · scikit-learn · scipy · pandas · seaborn

```bash
pip install timm imagehash grad-cam lime shap scikit-learn scipy pandas seaborn
```

---

## Repository structure

```
GhostFusion/
├── isic2018-bcn20000.ipynb   # complete pipeline: audit → training → evaluation → external validation → XAI
├── LICENSE                   # MIT
└── README.md
```

---

## Limitations

- Sensitivity for minority classes (MEL, DF, AKIEC, VASC) remains moderate; the class imbalance of ISIC 2018 is reflected in the gap between accuracy and balanced accuracy.
- Generalisation to BCN20000 is limited (48.51% accuracy), indicating dataset shift between acquisition sites.
- Latency was measured on Kaggle cloud CPU/T4; embedded or mobile hardware was not measured.
- The model is a research prototype and is **not** a medical device.

---

## Citation

If you use this code, please cite the associated article (details will be added after publication):

```bibtex
@article{gmfusionnet,
  title   = {GM-FusionNet: Lightweight GhostNet and MobileNetV3 Feature Fusion for Skin Lesion Classification},
  author  = hafiz Muhammad Zeeshan
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

The ISIC Archive, the HAM10000 dataset and the BCN20000 dataset creators for making their data publicly available.
