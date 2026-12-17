# Brain Tumor MRI Segmentation (ResNet-34 U-Net)

A minimalist, hospital-themed web application for **2D axial brain MRI tumor segmentation**, powered by a **ResNet-34 U-Net** running directly in the browser via **ONNX Runtime Web**.

**Live Demo:** [brain-tumor-segmentation-gray.vercel.app](https://brain-tumor-segmentation-gray.vercel.app)

> **Disclaimer:** Research demo, not for medical use.

---

## Overview

This project segments low-grade glioma (LGG) tumors from `256×256` axial brain MRI slices (TCGA-LGG cohort). Instead of requiring a heavy GPU/PyTorch backend to stay online, the trained PyTorch checkpoint (`models/best_unet.pt`, 24.4M parameters) is exported, quantized to INT8 ONNX, and gzip-compressed (`public/model/unet_int8.onnx.gz`, 15.6 MB) so inference runs 100% client-side in WebAssembly with local browser caching—making the site fast, serverless, and live anytime on Vercel.

---

## Web Application Features

- **Tumor Overlay**: Blends the predicted tumor mask onto the original `256×256` MRI slice with a crisp boundary contour, real-time **Decision threshold** (`0.10–0.90`) and **Overlay opacity** (`0.10–1.00`) sliders, and PNG export.
- **Tumor Area Measurement**: Reports predicted tumor size in **pixels** (`px`) and as a **percentage of the 65,536-pixel slice**.
- **Model Confidence**: Computes the **mean predicted probability inside the predicted tumor** alongside the slice-wide maximum probability and uncertain boundary pixel count (`0.25 ≤ p ≤ 0.75`).
- **Probability Heat Map**: Visualizes per-pixel probabilities over the grayscale MRI anatomy (`0.00` deep blue → `0.25` teal → `0.50` warm amber → `0.75` orange-red → `1.00` crimson) so users can inspect where the model is unsure around tumor margins.
- **Optional Ground-Truth Evaluation**: Uploading an optional true binary mask unlocks **Dice score** and **IoU (Jaccard)** tiles and overlays the ground-truth contour in green for visual comparison.
- **Built-In Test Samples**: Includes 3 unseen TCGA test slices (`TCGA_CS_6665_20010817`, `TCGA_DU_5852_19950709`, `TCGA_HT_7616_19940813`) for one-click evaluation.

---

## Model Architecture & Held-Out Test Results

- **Architecture**: U-Net with a `resnet34` encoder (`segmentation-models-pytorch`, `in_channels=3`, `classes=1`, 24,436,369 parameters)
- **Normalization**: Per-slice brain-pixel standardization (channel-wise mean and standard deviation computed over non-zero pixels)
- **Training**: 30 epochs (`results/history_unet.csv`, peak validation Dice `0.8856` at epoch 15)
- **Evaluation Cohort**: **22 unseen TCGA-LGG patients** (`results/metrics.csv`, `results/per_patient.csv`)

| Model | Mean Dice | Median Dice | False-Alarm Slices (Tumor-Free) | False-Alarm Rate |
| --- | :---: | :---: | :---: | :---: |
| **U-Net (ResNet-34)** | **0.858** (`0.8577`) | **0.889** (`0.8894`) | **11 / 483** | **2.3%** |
| FLAIR threshold (`k=1` baseline) | 0.147 (`0.1467`) | 0.107 (`0.1068`) | 454 / 483 | 94.0% |

Across the 22 unseen test patients, per-patient U-Net Dice scores range from `0.496` (`TCGA_DU_5852_19950709`) to `0.952` (`TCGA_CS_6290_20000917`), and the full per-patient comparison is viewable inside the web app's expandable benchmark drawer.

---

## Repository Structure

```text
brain-tumor-seg/
├── public/                     # Static Vercel site (HTML, CSS, JS, ONNX model, samples, benchmark JSON)
│   ├── index.html
│   ├── styles.css
│   ├── app.js                  # Client-side ONNX Runtime Web inference & canvas visualizations
│   ├── model/unet_int8.onnx.gz # Gzipped quantized ResNet-34 U-Net (15.6 MB)
│   ├── data/benchmark.json     # Held-out metrics & per-patient Dice scores
│   └── samples/                # Sample unseen MRI slices for instant demo
├── results/                    # Training logs, aggregate metrics, per-patient CSVs, worst_cases.png
├── models/                     # PyTorch checkpoint (best_unet.pt, gitignored)
├── server.py                   # Optional FastAPI server for local PyTorch inference
├── app.py / streamlit_app.py   # Earlier Gradio and Streamlit demo interfaces
├── vercel.json / .vercelignore # Vercel static deployment settings
├── Dockerfile / requirements.txt
└── README.md
```

---

## Run Locally

### Static Site (matches Vercel production)
```bash
python -m http.server 8000 --directory public
```
Open `http://localhost:8000`.

### Optional FastAPI + PyTorch Server
```bash
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8000
```

---

## Deploy to Vercel

1. Push changes to GitHub (`git push origin main`).
2. In Vercel Project Settings, ensure **Framework Preset** is set to `Other` (`null`) and **Root Directory** is `public` (or deploy via CLI with `npx vercel --prod`).
