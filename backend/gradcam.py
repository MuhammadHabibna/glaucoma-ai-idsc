"""
gradcam.py
Grad-CAM visualization for EfficientNet-B4.
Architecture from [IDSC]_D4.ipynb Cell 12.
"""

import os
import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
import cv2
import base64

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'model')
GRADCAM_PATH = os.path.join(MODEL_DIR, 'best_gradcam_model.pth')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

_gradcam_model = None


# ─── EfficientNet Grad-CAM Model (exact from notebook Cell 12) ───────────────

class EfficientNetGradCAM(nn.Module):
    """
    EfficientNet-B4 with gradient hooks for Grad-CAM.
    Classifier head matches notebook: Dropout → Linear(1792,128) → ReLU → Dropout → Linear(128,1) → Sigmoid
    """
    def __init__(self):
        super().__init__()
        base = models.efficientnet_b4(weights=None)
        self.features   = base.features
        self.avgpool    = base.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(1792, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        self.gradients   = None
        self.activations = None

    def save_gradient(self, grad):
        self.gradients = grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        if x.requires_grad:
            x.register_hook(self.save_gradient)
        self.activations = x

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def load_gradcam_model() -> EfficientNetGradCAM:
    global _gradcam_model
    if _gradcam_model is None:
        print(f"[GradCAM] Loading Grad-CAM model from {GRADCAM_PATH}...")
        model = EfficientNetGradCAM()
        if os.path.exists(GRADCAM_PATH):
            state = torch.load(GRADCAM_PATH, map_location=DEVICE)
            model.load_state_dict(state)
            print("  ✓ Grad-CAM weights loaded")
        else:
            print("  ⚠ Grad-CAM model not found — using random weights")
        model = model.to(DEVICE)
        model.eval()
        _gradcam_model = model
    return _gradcam_model


# ─── Grad-CAM Generation ──────────────────────────────────────────────────────

def generate_gradcam(model: EfficientNetGradCAM,
                     img_tensor: torch.Tensor) -> tuple:
    """
    Generate Grad-CAM heatmap.

    Args:
        model:      EfficientNetGradCAM
        img_tensor: (C, H, W) float, ImageNet normalized

    Returns:
        cam:  np.ndarray [0..1], shape (H, W)
        prob: float, sigmoid output
    """
    model.eval()
    inp = img_tensor.unsqueeze(0).to(DEVICE)
    inp.requires_grad_(True)

    # Forward pass
    output = model(inp)
    prob   = output.item()

    # Backprop on prediction to get gradients
    model.zero_grad()
    output.backward()

    # Get saved gradients and activations
    gradients   = model.gradients   # (1, C, H', W')
    activations = model.activations # (1, C, H', W')

    if gradients is None or activations is None:
        # Fallback: return blank heatmap
        return np.zeros((380, 380), dtype=np.float32), prob

    # GAP of gradients → weights
    weights = torch.mean(gradients, dim=[2, 3], keepdim=True)  # (1, C, 1, 1)
    cam     = torch.sum(weights * activations, dim=1, keepdim=True)  # (1, 1, H', W')
    cam     = torch.relu(cam)
    cam     = cam.squeeze().cpu().detach().numpy()

    # Normalize to [0, 1]
    if cam.max() > 0:
        cam = cam / cam.max()

    return cam, prob


def overlay_gradcam(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> str:
    """
    Overlay Grad-CAM heatmap on the original image.

    Args:
        img_rgb: uint8 RGB numpy array (380x380)
        cam:     float [0..1] CAM array (any size, resized internally)
        alpha:   blend factor (heatmap opacity)

    Returns:
        base64 JPEG string of the overlay
    """
    # Resize CAM to image size
    h, w = img_rgb.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))

    # Apply jet colormap
    heatmap = np.uint8(255 * cam_resized)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)  # BGR
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = (alpha * heatmap.astype(np.float32) +
               (1 - alpha) * img_rgb.astype(np.float32))
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # Encode
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode('.jpg', overlay_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buffer).decode('utf-8')


def run_gradcam_pipeline(img_tensor: torch.Tensor,
                          img_rgb_display: np.ndarray) -> dict:
    """
    Full Grad-CAM pipeline.

    Args:
        img_tensor:      (C, H, W) float, ImageNet normalized (from preprocessing)
        img_rgb_display: uint8 RGB (380x380) — original unprocessed for overlay

    Returns:
        dict with gradcam_overlay_b64 and model probability
    """
    model = load_gradcam_model()
    cam, prob = generate_gradcam(model, img_tensor)
    overlay_b64 = overlay_gradcam(img_rgb_display, cam)

    return {
        'gradcam_overlay_b64': overlay_b64,
        'gradcam_prob': round(prob, 4),
    }
