# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

DLGenAI Project (T3 2026) · Kaggle competition: pixel-level segmentation of four steel-surface defect types.

**Final model: Version 87**, public leaderboard **0.73718** (cut-off 0.65): 5-model ensemble (U-Net++ EfficientNet-B4, SegFormer-B2, U-Net EfficientNet-B3 + SCSE, U-Net ConvNeXt-Base, U-Net MiT-B4), all members retrained on the full labelled data.

---

## Problem

Each image is a 128 × 800 photo of a steel surface (stored with 3 identical channels, so effectively grayscale). For every test image and each of the four defect types (`defect_a`, `defect_b`, `defect_c`, `defect_d`), a mask must mark the exact defect pixels, or stay empty if the defect is absent. Masks are given and submitted in run-length encoding (RLE).

Score per defect: **0.7 × Dice** (on images that contain the defect) **+ 0.2 × (1 − false-positive rate) + 0.1 × empty accuracy**, averaged over the four defects.

Project report (9 pages, course guideline structure): [`reports/24ds3000094_DG_T32026.pdf`](reports/24ds3000094_DG_T32026.pdf).

---

## Folder structure

```
dlgenai-project-t3-2026/
├── DL-24ds3000094-notebook-t32026.ipynb   # final notebook (Kaggle Version 87): data, EDA, models, training,
│                                           #   tuning, W&B logging, ensembles and full-data retraining
├── README.md                               # this file
├── deployment/                             # Hugging Face Space: Gradio demo of the final ensemble
│   ├── app.py                              #   loads the final ensemble from a private model repo and predicts masks
│   ├── requirements.txt                    #   packages installed by the Space
│   └── README.md                           #   Space settings (Gradio SDK) and description
├── requirements.txt                        # Python packages used by the notebook
├── notebooks/                              # milestone notebooks
│   ├── milestone-1.ipynb
│   ├── milestone2.ipynb
│   ├── milestone-3.ipynb
│   ├── milestone-4.ipynb
│   └── milestone-5.ipynb
└── reports/                                # reports
    ├── 24ds3000094_DG_T32026.pdf           # project report, 9 pages (course guideline structure)
    ├── Milestone_1_Report.pdf
    ├── Milestone_2_Report.pdf
    ├── Milestone_3_Report.pdf
    ├── Milestone_4_Report.pdf
    ├── Milestone_5_Report.pdf
    └── README.md
```

---

## Demo

The final ensemble (Version 87) is deployed as a Gradio app on a Hugging Face Space (ZeroGPU): upload a 128 × 800 steel image
to get the predicted mask for each defect type, an overlay, pixel counts and the RLE string. The app code is in
[`deployment/`](deployment/); the trained ensemble is loaded from a private Hugging Face model repository.

**Live app:** [huggingface.co/spaces/RShunmugam/surfaceguard-demo](https://huggingface.co/spaces/RShunmugam/surfaceguard-demo)

---

## Experiment tracking

All training runs, model artifacts (weights, settings and tuned thresholds), ensembles and their lineage are logged to the Weights & Biases project `24ds3000094-t32026`.

## Reproducibility

A fixed seed (42) and identical data split, preprocessing and settings reproduce the same leaderboard scores to five decimals on the same hardware (for example U-Net++ EfficientNet-B4: 0.68123 in both V42 and V49). On a different GPU or CUDA version, results differ by a few thousandths.
