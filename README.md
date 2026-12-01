# Explainable Pneumonia Detection from Chest X-ray Images

A deep-learning research project for binary classification of chest X-ray images into **NORMAL** and **PNEUMONIA**, with model comparison, ensemble learning, statistical evaluation, and explainability analysis.

> **Research-use disclaimer:** This repository is an experimental research implementation, not a clinically validated diagnostic system. It must not be used to make medical decisions.

## Overview

The notebook implements an end-to-end workflow covering:

1. Runtime, TensorFlow and GPU configuration.
2. Chest X-ray dataset inspection, integrity checks and exploratory analysis.
3. Exact-duplicate detection and leakage-aware development-set splitting.
4. Image preprocessing and class-weighted training.
5. Transfer-learning models:
   - EfficientNetB0
   - DenseNet121
   - ConvNeXt-Tiny
6. Validation-based model comparison and weighted soft-voting ensemble.
7. Evaluation on the held-out test set and bootstrap-based statistical analysis.
8. Explainability experiments, including Grad-CAM and Integrated Gradients.
9. Quantitative comparison of explanations and an attribution-faithfulness experiment.

## Dataset

The notebook is configured for the **Chest X-Ray Images (Pneumonia)** dataset by Paul Mooney, commonly distributed through Kaggle.

The notebook expects the dataset to have this directory structure:

```text
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

Download the dataset from its original Kaggle source and review the dataset's terms and licence before use or redistribution. **The dataset images are not included in this repository.**

The notebook initially audits the supplied dataset and then creates a new training/validation split from the original training partition after checking exact image duplicates. The official test partition is kept separate.

The notebook's recorded leakage-aware split is:

| Split | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Training | 1,140 | 3,295 | 4,435 |
| Validation | 201 | 580 | 781 |
| Test | 234 | 390 | 624 |

These counts describe the notebook's recorded run; results may differ if the data or execution environment changes.

## Running the notebook

The notebook was developed in a Kaggle Notebook environment and uses Kaggle input paths and GPU-related configuration.

1. Create a Kaggle account and obtain access to the dataset.
2. Create a new Kaggle Notebook.
3. Add the Chest X-Ray Images (Pneumonia) dataset to the notebook.
4. Enable a GPU accelerator in the notebook settings.
5. Import `pneumonia_xai.ipynb` or upload it to the Kaggle Notebook.
6. Run the notebook cells in order.

The notebook currently uses a Kaggle-specific dataset path:

```python
/kaggle/input/datasets/paultimothymooney/chest-xray-pneumonia/chest_xray
```

If your Kaggle dataset mount path differs, update `DATASET_DIR` in the notebook before running it.

Training all models and running the explainability experiments can require substantial GPU memory and execution time. A GPU-enabled environment is recommended.

## Main configuration recorded in the notebook

- Image size: 224 × 224
- Batch size: 32
- Random seed: 42
- Binary classes: `NORMAL` and `PNEUMONIA`
- Framework: TensorFlow / Keras
- Models: EfficientNetB0, DenseNet121 and ConvNeXt-Tiny

The notebook records the package versions from its original execution environment. The `requirements.txt` file provides the principal Python dependencies; exact compatibility can depend on the runtime and GPU environment.

## Repository structure

```text
pneumonia-xai/
├── pneumonia_xai.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Reproducibility and interpretation

- The notebook sets random seeds and enables TensorFlow deterministic operations where supported.
- Exact image duplicates are checked to reduce the risk of overlap between training, validation and test partitions.
- The official test partition is kept separate from the development split.
- Ensemble weights and decision thresholds should be selected using development data, not tuned on the held-out test set.
- Explainability heatmaps are model explanations, not proof that a model is reasoning clinically correctly.

## Limitations

- Performance on this dataset does not establish generalisation to other hospitals, scanners, patient populations or clinical settings.
- Dataset labels and image quality may contain biases or noise.
- High classification metrics alone do not demonstrate clinical utility.
- External validation, clinical review, calibration analysis and prospective evaluation would be required before any clinical use.

## Citation

If you use this implementation, please cite this repository and the original dataset. Add the relevant paper citation here when a manuscript describing this work is published.

## Author

**[Your Name]**

Add your preferred academic affiliation, email address, Google Scholar profile and ORCID here if you want them displayed publicly.
