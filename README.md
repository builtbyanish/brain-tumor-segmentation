# Brain Tumor Segmentation

Minimalist hospital-themed web app for axial brain MRI tumor segmentation using a ResNet-34 U-Net, powered by **ONNX Runtime Web** so it runs 100% client-side on static hosting like Vercel (`*.vercel.app`) — always live, with zero server cold starts.

> **Disclaimer:** Research demo, not for medical use.

## Features
- **Tumor overlay** blended onto the original 256&times;256 MRI slice with real-time threshold and opacity sliders
- **Tumor area** in pixels and as a percentage of the slice
- **Model confidence** (average probability inside the predicted tumor)
- **Probability heat map** highlighting uncertain pixels around `p = 0.50`
- **Conditional Dice score & IoU** displayed only when an optional ground-truth mask is uploaded
- **Model test results**: mean Dice **0.858** on **22 unseen patients** and **2.3%** false-alarm rate (`11 / 483` tumor-free slices)

## Deploy to Vercel (Free, Always-Live `*.vercel.app` Link)

`vercel.json` is pre-configured with `"outputDirectory": "public"` (~24 MB total including the quantized ONNX model `public/model/unet_int8.onnx`).

1. **Via Vercel CLI**:
   ```bash
   npx vercel login
   npx vercel --prod
   ```
2. **Or via GitHub + Vercel Dashboard**:
   Push this repo to GitHub, open [vercel.com/new](https://vercel.com/new), import `builtbyanish/brain-tumor-segmentation`, and click **Deploy**.

## Run Locally

```bash
python -m http.server 8000 --directory public
```

Open `http://localhost:8000`.
