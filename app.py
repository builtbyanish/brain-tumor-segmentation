from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import segmentation_models_pytorch as smp
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = "models/best_unet.pt"

model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1).to(DEVICE)
model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
model.eval()

CUSTOM_CSS = """
.gradio-container { max-width: 1100px !important; margin: 0 auto !important; padding: 28px 24px 36px !important; background: #F7F9FB !important; line-height: 1.5; }
.clinical-header { padding: 4px 0 18px; border-bottom: 1px solid #E3E8EE; margin-bottom: 20px; }
.clinical-header h1 { margin: 0; font-size: 20px; font-weight: 600; color: #0F172A; letter-spacing: -0.01em; }
.clinical-header p { margin: 2px 0 0; font-size: 13px; color: #64748B; }
.clinical-card { background: #FFFFFF !important; border: 1px solid #E3E8EE !important; border-radius: 12px !important; padding: 20px !important; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05) !important; }
.card-label { font-size: 11px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: #64748B; margin-bottom: 8px; }
.clinical-accordion { background: #FFFFFF !important; border: 1px solid #E3E8EE !important; border-radius: 12px !important; margin-top: 16px !important; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05) !important; }
.stats-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 8px; }
.stat-tile { background: #F7F9FB; border: 1px solid #E3E8EE; border-radius: 10px; padding: 12px 14px; }
.stat-label { font-size: 11px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; color: #64748B; margin-bottom: 6px; }
.stat-value { font-size: 22px; font-weight: 600; color: #0E7C86; font-variant-numeric: tabular-nums; line-height: 1.2; }
.stat-value.muted { color: #94A3B8; }
.chip { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
.chip-detected { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
.chip-clear { background: #F1F5F9; color: #334155; border: 1px solid #E3E8EE; }
.chip-idle { background: #FFFFFF; color: #64748B; border: 1px solid #E3E8EE; }
.clinical-note { margin-top: 10px; font-size: 13px; color: #64748B; }
.clinical-footer { text-align: center; font-size: 12px; color: #64748B; margin-top: 24px; padding-top: 16px; border-top: 1px solid #E3E8EE; }
"""


def build_theme() -> gr.themes.Base:
    """Create a light-only clinical Gradio theme with a single teal accent."""
    teal = gr.themes.Color(
        c50="#F0FDFA", c100="#CCFBF1", c200="#99F6E4", c300="#5EEAD4",
        c400="#2DD4BF", c500="#0E7C86", c600="#0B666F", c700="#095259",
        c800="#073E44", c900="#052C30", c950="#031D20", name="clinical_teal",
    )
    return gr.themes.Base(
        primary_hue=teal,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_md,
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#F7F9FB", body_background_fill_dark="#F7F9FB",
        background_fill_primary="#FFFFFF", background_fill_primary_dark="#FFFFFF",
        background_fill_secondary="#F7F9FB", background_fill_secondary_dark="#F7F9FB",
        block_background_fill="#FFFFFF", block_background_fill_dark="#FFFFFF",
        block_border_color="#E3E8EE", block_border_color_dark="#E3E8EE",
        border_color_primary="#E3E8EE", border_color_primary_dark="#E3E8EE",
        body_text_color="#0F172A", body_text_color_dark="#0F172A",
        body_text_color_subdued="#64748B", body_text_color_subdued_dark="#64748B",
        color_accent="#0E7C86",
        slider_color="#0E7C86", slider_color_dark="#0E7C86",
        block_radius="10px", container_radius="12px",
        button_large_radius="10px", button_medium_radius="10px",
        button_primary_background_fill="#0E7C86", button_primary_background_fill_dark="#0E7C86",
        button_primary_background_fill_hover="#0B666F", button_primary_background_fill_hover_dark="#0B666F",
        button_primary_border_color="#0E7C86", button_primary_border_color_dark="#0E7C86",
        button_primary_text_color="#FFFFFF", button_primary_text_color_dark="#FFFFFF",
        button_secondary_background_fill="#FFFFFF", button_secondary_background_fill_dark="#FFFFFF",
        button_secondary_background_fill_hover="#F7F9FB", button_secondary_background_fill_hover_dark="#F7F9FB",
        button_secondary_border_color="#E3E8EE", button_secondary_border_color_dark="#E3E8EE",
        button_secondary_text_color="#475569", button_secondary_text_color_dark="#475569",
    )


def prepare_image(img: np.ndarray) -> np.ndarray:
    """Normalize grayscale, LA, RGB, or RGBA input to a 256x256 uint8 RGB array."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.shape[2] in (1, 2):
        arr = cv2.cvtColor(arr[..., 0], cv2.COLOR_GRAY2RGB)
    elif arr.shape[2] >= 3:
        arr = arr[..., :3]
    if arr.shape[:2] != (256, 256):
        arr = cv2.resize(arr, (256, 256))
    return arr.astype(np.uint8)


def predict_mask(rgb: np.ndarray, threshold: float) -> np.ndarray:
    """Run per-slice brain-pixel normalization and U-Net inference."""
    x = rgb.astype(np.float32)
    brain = x[x.sum(-1) > 0]
    mu, sd = (brain.mean(0), brain.std(0) + 1e-6) if brain.size else (0, 1)
    t = torch.from_numpy(((x - mu) / sd).transpose(2, 0, 1)).float()[None].to(DEVICE)

    with torch.no_grad():
        return (torch.sigmoid(model(t))[0, 0] > threshold).cpu().numpy()


def render_overlay(rgb: np.ndarray, mask: np.ndarray, opacity: float) -> np.ndarray:
    """Blend red tumor mask onto the RGB slice using the configured opacity."""
    out = rgb.copy()
    alpha = float(opacity)
    out[mask] = ((1.0 - alpha) * out[mask] + alpha * np.array([255, 0, 0])).astype(np.uint8)
    return out


def format_results_html(
    area_px: int | None,
    total_px: int | None,
    note: str = "",
) -> str:
    """Render the three clinical stat tiles as HTML."""
    if area_px is None or total_px is None:
        chip = '<span class="chip chip-idle">Awaiting scan</span>'
        area_val = '<div class="stat-value muted">&mdash;</div>'
        pct_val = '<div class="stat-value muted">&mdash;</div>'
    elif area_px > 0:
        chip = '<span class="chip chip-detected">Tumor detected</span>'
        area_val = f'<div class="stat-value">{area_px:,} px</div>'
        pct_val = f'<div class="stat-value">{area_px / total_px:.1%}</div>'
    else:
        chip = '<span class="chip chip-clear">No tumor detected</span>'
        area_val = '<div class="stat-value">0 px</div>'
        pct_val = '<div class="stat-value">0.0%</div>'

    note_html = f'<div class="clinical-note">{note}</div>' if note else ""
    return (
        '<div class="stats-grid">'
        f'<div class="stat-tile"><div class="stat-label">Status</div>{chip}</div>'
        f'<div class="stat-tile"><div class="stat-label">Tumor area</div>{area_val}</div>'
        f'<div class="stat-tile"><div class="stat-label">Slice coverage</div>{pct_val}</div>'
        "</div>"
        f"{note_html}"
    )


def analyze_slice(
    img: np.ndarray | None,
    threshold: float,
    opacity: float,
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Validate input, run segmentation, and return original, overlay, and HTML stats."""
    if img is None:
        return None, None, format_results_html(
            None, None, "Please upload an MRI slice in the Scan panel to run analysis."
        )

    rgb = prepare_image(img)
    mask = predict_mask(rgb, threshold)
    overlay = render_overlay(rgb, mask, opacity)
    return rgb, overlay, format_results_html(int(mask.sum()), int(mask.size))


def clear_outputs() -> tuple[None, None, None, str]:
    """Reset scan input and result panels to the initial state."""
    return None, None, None, format_results_html(
        None, None, "Upload an MRI slice to view segmentation results."
    )


def discover_samples(samples_dir: str = "samples") -> list[list[str]]:
    """Return image paths under samples/ if present, or an empty list."""
    root = Path(samples_dir)
    if not root.is_dir():
        return []
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts)
    return [[str(p)] for p in files]


def build_app() -> gr.Blocks:
    """Construct the minimal clinical Gradio Blocks interface."""
    initial_html = format_results_html(
        None, None, "Upload an MRI slice to view segmentation results."
    )

    with gr.Blocks(title="Brain Tumor Segmentation") as blocks:
        gr.HTML(
            '<header class="clinical-header">'
            "<h1>Brain Tumor Segmentation</h1>"
            "<p>MRI slice analysis with U-Net</p>"
            "</header>"
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes=["clinical-card"]):
                gr.HTML('<div class="card-label">Scan</div>')
                input_img = gr.Image(
                    type="numpy",
                    image_mode=None,
                    sources=["upload", "clipboard"],
                    show_label=False,
                    height=300,
                )
                with gr.Row():
                    run_btn = gr.Button("Run analysis", variant="primary", scale=2)
                    clear_btn = gr.Button("Clear", variant="secondary", scale=1)

            with gr.Column(scale=7, elem_classes=["clinical-card"]):
                gr.HTML('<div class="card-label">Result</div>')
                with gr.Row():
                    orig_img = gr.Image(
                        type="numpy",
                        label="Original",
                        interactive=False,
                        height=250,
                        buttons=["download", "fullscreen"],
                    )
                    overlay_img = gr.Image(
                        type="numpy",
                        label="Tumor overlay",
                        interactive=False,
                        height=250,
                        buttons=["download", "fullscreen"],
                    )
                results_html = gr.HTML(value=initial_html)

        with gr.Accordion("Settings", open=False, elem_classes=["clinical-accordion"]):
            with gr.Row():
                threshold_slider = gr.Slider(
                    minimum=0.1,
                    maximum=0.9,
                    value=0.5,
                    step=0.05,
                    label="Confidence threshold",
                    info="Probability cutoff for tumor pixel classification.",
                )
                opacity_slider = gr.Slider(
                    minimum=0.1,
                    maximum=1.0,
                    value=0.5,
                    step=0.05,
                    label="Overlay opacity",
                    info="Transparency of the red segmentation overlay.",
                )

        sample_rows = discover_samples()
        if sample_rows:
            gr.Examples(
                examples=sample_rows,
                inputs=input_img,
                outputs=[orig_img, overlay_img, results_html],
                fn=lambda img: analyze_slice(img, 0.5, 0.5),
                run_on_click=True,
                label="Sample slices",
            )

        gr.HTML('<footer class="clinical-footer">Research demo only. Not for medical use.</footer>')

        analysis_inputs = [input_img, threshold_slider, opacity_slider]
        analysis_outputs = [orig_img, overlay_img, results_html]

        run_btn.click(analyze_slice, inputs=analysis_inputs, outputs=analysis_outputs)
        input_img.upload(analyze_slice, inputs=analysis_inputs, outputs=analysis_outputs)
        threshold_slider.release(analyze_slice, inputs=analysis_inputs, outputs=analysis_outputs)
        opacity_slider.release(analyze_slice, inputs=analysis_inputs, outputs=analysis_outputs)
        clear_btn.click(clear_outputs, outputs=[input_img, orig_img, overlay_img, results_html])
        input_img.clear(clear_outputs, outputs=[input_img, orig_img, overlay_img, results_html])

    return blocks


demo = build_app()

if __name__ == "__main__":
    demo.launch(theme=build_theme(), css=CUSTOM_CSS)
