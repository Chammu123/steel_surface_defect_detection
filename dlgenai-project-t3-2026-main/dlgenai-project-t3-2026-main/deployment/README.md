---
title: SurfaceGuard AI
emoji: 🔍
colorFrom: blue
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
---

# SurfaceGuard AI: steel surface defect segmentation

**Live app:** [huggingface.co/spaces/RShunmugam/surfaceguard-demo](https://huggingface.co/spaces/RShunmugam/surfaceguard-demo)

Demo of the final DLGenAI project ensemble (public leaderboard **0.73718**): five members, all retrained on the full labelled
data: U-Net++ EfficientNet-B4, U-Net ConvNeXt-Base and U-Net MiT-B4 (strong augmentation, 4-view flip TTA), plus SegFormer-B2
and U-Net EfficientNet-B3 + SCSE (light augmentation, 2-view TTA). Soft voting, then per-defect thresholds and minimum areas
tuned on the held-out version of the same ensemble.

Upload a 128 × 800 grayscale steel image; the app shows the predicted masks for the four defect types, a table with
pixel counts, and the RLE string in the competition format. Runs on ZeroGPU (a GPU is attached for each prediction; a few seconds per image).

> If the app shows "Starting" or "Building", please wait about 1–2 minutes: the free Space sleeps when unused and reloads the model when it wakes up.
