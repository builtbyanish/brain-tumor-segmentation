import cv2, numpy as np, torch, gradio as gr
import segmentation_models_pytorch as smp

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = "models/best_unet.pt"

model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1).to(DEVICE)
model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
model.eval()

def segment(img):
    x = img[..., :3]
    if x.shape[:2] != (256, 256):
        x = cv2.resize(x, (256, 256))
    x = x.astype(np.float32)


    brain = x[x.sum(-1) > 0]
    mu, sd = (brain.mean(0), brain.std(0) + 1e-6) if brain.size else (0, 1)
    t = torch.from_numpy(((x - mu) / sd).transpose(2, 0, 1)).float()[None].to(DEVICE)

    with torch.no_grad():
        mask = (torch.sigmoid(model(t))[0, 0] > 0.5).cpu().numpy()

    out = x.astype(np.uint8).copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    area = int(mask.sum())
    text = f"Tumor area: {area} px ({area / mask.size:.1%} of the slice)" if area else "No tumor detected"
    return out, text

demo = gr.Interface(
    fn=segment,
    inputs=gr.Image(type="numpy", label="MRI slice (256x256, 3 channels)"),

    outputs=[gr.Image(label="Tumor outline"), gr.Text(label="Result")],
    title="Brain tumor segmentation (U-Net)",
    description="Upload an LGG MRI slice exported as PNG. Research demo only, not for medical use.",
)

if __name__ == "__main__":
    demo.launch()