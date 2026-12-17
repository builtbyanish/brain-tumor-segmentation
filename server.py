"""FastAPI backend for minimalist brain tumor MRI segmentation web app."""

from __future__ import annotations

import base64
import csv
import io
import os
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_PATH = Path(os.environ.get("CKPT_PATH", "models/best_unet.pt"))
WEIGHTS_URL = os.environ.get("WEIGHTS_URL", "")
SAMPLES_DIR = Path("samples")
RESULTS_DIR = Path("results")
STATIC_DIR = Path("public")
IMAGE_SIZE = (256, 256)
ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

_MODEL: torch.nn.Module | None = None


def ensure_weights() -> None:
    """Download model weights from WEIGHTS_URL if the local checkpoint is missing."""
    if CKPT_PATH.exists():
        return
    if not WEIGHTS_URL or WEIGHTS_URL.startswith("PASTE"):
        raise FileNotFoundError(
            f"Checkpoint not found at {CKPT_PATH} and WEIGHTS_URL is not configured."
        )
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(WEIGHTS_URL, CKPT_PATH)


def get_model() -> torch.nn.Module:
    """Load and cache the ResNet-34 U-Net segmentation model."""
    global _MODEL
    if _MODEL is None:
        ensure_weights()
        model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1).to(DEVICE)
        state = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        _MODEL = model
    return _MODEL


def _build_uncertainty_lut() -> np.ndarray:
    """Build a 256-entry RGB lookup table highlighting uncertainty near p=0.5."""
    anchors = np.array(
        [
            [0.00, 30, 64, 175],   # Cool deep blue (very low)
            [0.25, 14, 116, 144],  # Clinical teal (low)
            [0.50, 245, 158, 11],  # Warm amber (decision boundary / unsure)
            [0.75, 234, 88, 12],   # Orange-red (elevated)
            [1.00, 185, 28, 28],   # Deep crimson (high confidence tumor)
        ],
        dtype=np.float32,
    )
    xp = anchors[:, 0] * 255.0
    x = np.arange(256, dtype=np.float32)
    lut = np.stack([np.interp(x, xp, anchors[:, c]) for c in (1, 2, 3)], axis=-1)
    return lut.astype(np.uint8)


HEATMAP_LUT = _build_uncertainty_lut()


def decode_image_to_rgb(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes into a 256x256 uint8 RGB array."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            arr = np.asarray(img)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    if arr.dtype == np.uint16:
        max_val = float(arr.max())
        arr = ((arr.astype(np.float32) / max_val) * 255.0).astype(np.uint8) if max_val > 0 else arr.astype(np.uint8)

    if arr.ndim == 2:
        rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.shape[2] in (1, 2):
        rgb = cv2.cvtColor(arr[..., 0], cv2.COLOR_GRAY2RGB)
    else:
        rgb = arr[..., :3].astype(np.uint8)

    if rgb.shape[:2] != IMAGE_SIZE:
        rgb = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return rgb


def decode_mask(data: bytes) -> np.ndarray:
    """Decode an uploaded ground-truth mask into a 256x256 boolean array."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            arr = np.asarray(img.convert("L"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid mask file: {exc}") from exc

    if arr.shape[:2] != IMAGE_SIZE:
        arr = cv2.resize(arr, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
    return arr > 127 if arr.max() > 1 else arr > 0


def predict_probabilities(rgb: np.ndarray) -> np.ndarray:
    """Run per-slice brain-pixel normalization and return a 256x256 probability map."""
    x = rgb.astype(np.float32)
    brain = x[x.sum(-1) > 0]
    mu, sd = (brain.mean(0), brain.std(0) + 1e-6) if brain.size else (0.0, 1.0)
    tensor = torch.from_numpy(((x - mu) / sd).transpose(2, 0, 1)).float()[None].to(DEVICE)

    model = get_model()
    with torch.no_grad():
        probs = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
    return np.clip(probs, 0.0, 1.0)


def encode_png_data_url(rgb: np.ndarray) -> str:
    """Encode a uint8 RGB array as a base64 PNG data URL."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_tumor_overlay(
    rgb: np.ndarray,
    pred_mask: np.ndarray,
    opacity: float,
    true_mask: np.ndarray | None = None,
) -> str:
    """Blend predicted tumor mask (red) and optional true mask contour (emerald)."""
    out = rgb.copy().astype(np.float32)
    fill_color = np.array([220.0, 38.0, 38.0], dtype=np.float32)
    if pred_mask.any():
        out[pred_mask] = (1.0 - opacity) * out[pred_mask] + opacity * fill_color

    canvas = np.clip(out, 0, 255).astype(np.uint8)
    if pred_mask.any():
        contours, _ = cv2.findContours(
            pred_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, contours, -1, (239, 68, 68), 1, lineType=cv2.LINE_AA)

    if true_mask is not None and true_mask.any():
        gt_contours, _ = cv2.findContours(
            true_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(canvas, gt_contours, -1, (16, 185, 129), 1, lineType=cv2.LINE_AA)

    return encode_png_data_url(canvas)


def render_probability_heatmap(rgb: np.ndarray, probs: np.ndarray) -> str:
    """Render probability heatmap blended over grayscale MRI anatomy."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    base = np.stack([gray, gray, gray], axis=-1).astype(np.float32)

    indices = np.clip((probs * 255.0).round().astype(np.uint8), 0, 255)
    colored = HEATMAP_LUT[indices].astype(np.float32)

    # Keep background brain anatomy clean while clearly exposing uncertain halos (p >= 0.04)
    alpha = np.clip((probs - 0.03) / 0.30, 0.0, 0.82)[..., None]
    blended = (1.0 - alpha) * base + alpha * colored
    return encode_png_data_url(np.clip(blended, 0, 255).astype(np.uint8))


def compute_overlap_metrics(pred_mask: np.ndarray, true_mask: np.ndarray) -> dict[str, float | int]:
    """Compute Dice score and IoU (Jaccard) between predicted and ground-truth masks."""
    pred_sum = int(pred_mask.sum())
    true_sum = int(true_mask.sum())
    intersection = int(np.logical_and(pred_mask, true_mask).sum())
    union = int(np.logical_or(pred_mask, true_mask).sum())

    if pred_sum + true_sum == 0:
        dice = 1.0
        iou = 1.0
    else:
        dice = (2.0 * intersection) / (pred_sum + true_sum)
        iou = (intersection / union) if union > 0 else 0.0

    return {
        "dice_score": round(float(dice), 4),
        "iou_score": round(float(iou), 4),
        "true_area_px": true_sum,
        "intersection_px": intersection,
    }


def load_benchmark_data() -> dict[str, Any]:
    """Read held-out test metrics and per-patient Dice results from results/ CSVs."""
    metrics_path = RESULTS_DIR / "metrics.csv"
    patients_path = RESULTS_DIR / "per_patient.csv"

    summary: dict[str, Any] = {
        "cohort_patients": 22,
        "unet_mean_dice": 0.858,
        "unet_median_dice": 0.889,
        "unet_false_alarm_slices": 11,
        "tumor_free_slices": 483,
        "unet_false_alarm_rate_pct": round(11 / 483 * 100, 2),
        "baseline_mean_dice": 0.147,
        "baseline_false_alarm_slices": 454,
        "baseline_false_alarm_rate_pct": round(454 / 483 * 100, 1),
    }

    if metrics_path.exists():
        with metrics_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                name = row.get("model", "")
                mean_d = float(row["mean_dice"])
                med_d = float(row["median_dice"])
                fa = int(row["false_alarm_slices"])
                tf = int(row["tumor_free_slices"])
                rate = round((fa / tf) * 100, 2) if tf > 0 else 0.0
                if "U-Net" in name:
                    summary.update(
                        {
                            "unet_mean_dice": round(mean_d, 3),
                            "unet_mean_dice_exact": round(mean_d, 4),
                            "unet_median_dice": round(med_d, 3),
                            "unet_false_alarm_slices": fa,
                            "tumor_free_slices": tf,
                            "unet_false_alarm_rate_pct": rate,
                        }
                    )
                else:
                    summary.update(
                        {
                            "baseline_mean_dice": round(mean_d, 3),
                            "baseline_false_alarm_slices": fa,
                            "baseline_false_alarm_rate_pct": round(rate, 1),
                        }
                    )

    per_patient: list[dict[str, Any]] = []
    if patients_path.exists():
        with patients_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pid = row.get("") or row.get("patient_id") or ""
                if not pid:
                    continue
                per_patient.append(
                    {
                        "patient_id": pid,
                        "baseline_dice": round(float(row["baseline"]), 3),
                        "unet_dice": round(float(row["unet"]), 3),
                    }
                )
        summary["cohort_patients"] = len(per_patient)

    return {"summary": summary, "per_patient": per_patient}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm up the U-Net model at startup so first request is instant."""
    get_model()
    yield


app = FastAPI(title="Brain Tumor Segmentation", lifespan=lifespan)
if SAMPLES_DIR.is_dir():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")


@app.get("/")
async def index() -> FileResponse:
    """Serve the minimalist clinical UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> JSONResponse:
    """Health check endpoint for always-live hosting probes."""
    return JSONResponse({"status": "ok", "device": DEVICE, "model_loaded": _MODEL is not None})


@app.get("/api/info")
async def api_info() -> JSONResponse:
    """Return available sample slices and held-out benchmark metrics."""
    samples = []
    if SAMPLES_DIR.is_dir():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in ALLOWED_EXTS:
                samples.append(
                    {
                        "filename": p.name,
                        "label": p.stem.replace("_", " "),
                        "url": f"/samples/{p.name}",
                    }
                )
    benchmark = load_benchmark_data()
    return JSONResponse({"samples": samples, "benchmark": benchmark})


@app.post("/api/analyze")
async def analyze(
    slice_file: UploadFile | None = File(default=None),
    sample_name: str | None = Form(default=None),
    mask_file: UploadFile | None = File(default=None),
    threshold: float = Form(default=0.5),
    opacity: float = Form(default=0.5),
) -> JSONResponse:
    """Run U-Net segmentation on an uploaded or sample MRI slice."""
    threshold = float(np.clip(threshold, 0.05, 0.95))
    opacity = float(np.clip(opacity, 0.1, 1.0))

    if slice_file is not None and slice_file.filename:
        raw_bytes = await slice_file.read()
    elif sample_name:
        safe_name = Path(sample_name).name
        sample_path = SAMPLES_DIR / safe_name
        if not sample_path.is_file():
            raise HTTPException(status_code=404, detail="Sample slice not found.")
        raw_bytes = sample_path.read_bytes()
    else:
        raise HTTPException(status_code=400, detail="Please upload an MRI slice or select a sample.")

    rgb = decode_image_to_rgb(raw_bytes)
    probs = predict_probabilities(rgb)
    pred_mask = probs > threshold

    true_mask: np.ndarray | None = None
    overlap_metrics: dict[str, float | int] | None = None
    if mask_file is not None and mask_file.filename:
        mask_bytes = await mask_file.read()
        if mask_bytes:
            true_mask = decode_mask(mask_bytes)
            overlap_metrics = compute_overlap_metrics(pred_mask, true_mask)

    area_px = int(pred_mask.sum())
    total_px = int(pred_mask.size)
    area_pct = round((area_px / total_px) * 100.0, 2)
    confidence = round(float(probs[pred_mask].mean()), 4) if area_px > 0 else None
    uncertain_px = int(((probs >= 0.25) & (probs <= 0.75)).sum())

    return JSONResponse(
        {
            "status": "detected" if area_px > 0 else "clear",
            "tumor_area_px": area_px,
            "total_px": total_px,
            "tumor_area_pct": area_pct,
            "model_confidence": confidence,
            "max_probability": round(float(probs.max()), 4),
            "uncertain_px": uncertain_px,
            "threshold": threshold,
            "opacity": opacity,
            "has_true_mask": true_mask is not None,
            "overlap": overlap_metrics,
            "images": {
                "original": encode_png_data_url(rgb),
                "overlay": render_tumor_overlay(rgb, pred_mask, opacity, true_mask),
                "heatmap": render_probability_heatmap(rgb, probs),
            },
        }
    )


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="public")
