"""
preprocessing.py
Exact preprocessing pipeline from [IDSC]_D4.ipynb notebook.

Inference uses test_transform (no augmentation):
  1. Resize 380x380
  2. ImageNet Normalize (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
  3. ToTensorV2

For DISPLAY purposes only, we also apply CLAHE on the cropped image
without normalization so the user can see the enhancement.
"""

import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMG_SIZE = 380
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ─── Exact test_transform from notebook ─────────────────────────────────────
test_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2()
])

# ─── Display transform: CLAHE applied, no normalization ──────────────────────
display_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.CLAHE(clip_limit=2.0, p=1.0),
])


# ─── Quality Score (proxy via image sharpness) ───────────────────────────────

def compute_quality_score(img_rgb: np.ndarray) -> float:
    """
    Proxy Quality Score using Laplacian variance (sharpness).
    Maps to 1–5 scale matching the dataset QS convention.
    
    QS < 3 → reject (same rule as dataset).
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    
    # Resize to a fixed dimension to standardize the variance scale regardless of original upload size
    gray_resized = cv2.resize(gray, (300, 300))
    lap_var = cv2.Laplacian(gray_resized, cv2.CV_64F).var()
    print(f"[Preprocessing] Calculated Laplacian Variance: {lap_var:.2f}")

    # Retinal fundus images are naturally smooth (except for vessels).
    # Typical variance is much lower than natural images.
    if lap_var < 3.0:
        return 1.0  # Extremely blurry
    elif lap_var < 8.0:
        return 2.0  # Blurry, reject
    elif lap_var < 15.0:
        return 3.0  # Acceptable
    elif lap_var < 25.0:
        return 4.0  # Good
    else:
        return 5.0  # Excellent


# ─── Auto-crop fundus ROI ─────────────────────────────────────────────────────

def auto_crop_fundus(img_rgb: np.ndarray) -> np.ndarray:
    """
    Auto-detect and crop the circular fundus region.
    Uses LAB L-channel thresholding to find the bright retinal disc area.
    Falls back to the full image if detection fails.
    """
    img_lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    L = img_lab[:, :, 0]

    # Threshold to find bright fundus region
    _, mask = cv2.threshold(L, 30, 255, cv2.THRESH_BINARY)

    # Morphological clean-up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Find largest contour = fundus boundary
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_rgb  # fallback

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    # Add small padding
    pad = 10
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(img_rgb.shape[1], x + w + pad)
    y2 = min(img_rgb.shape[0], y + h + pad)

    cropped = img_rgb[y1:y2, x1:x2]
    if cropped.size == 0:
        return img_rgb

    return cropped


# ─── Main preprocessing pipeline ─────────────────────────────────────────────

def preprocess_image(img_bytes: bytes) -> dict:
    """
    Full preprocessing pipeline for inference:
    1. Decode image bytes → RGB numpy array
    2. Compute Quality Score
    3. Auto-crop fundus ROI
    4. Display: resize 380×380 + CLAHE (for UI)
    5. Inference: test_transform → tensor (no augmentation)

    Returns:
        {
            'quality_score': float,
            'passed_gate': bool,
            'original_b64': str,       # 380x380 original
            'preprocessed_b64': str,   # 380x380 CLAHE enhanced
            'tensor': torch.Tensor,    # normalized tensor for model
        }
    """
    # Decode
    nparr = np.frombuffer(img_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Cannot decode image. Please upload a valid JPEG/PNG.")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Quality Gate
    quality_score = compute_quality_score(img_rgb)
    passed_gate = quality_score >= 3.0

    # Auto-crop fundus
    cropped = auto_crop_fundus(img_rgb)

    # Original display (resize only, no CLAHE)
    original_display = cv2.resize(cropped, (IMG_SIZE, IMG_SIZE))
    original_b64 = ndarray_to_b64(original_display)

    # Preprocessed display (CLAHE enhanced)
    display_result = display_transform(image=cropped)
    preprocessed_display = display_result['image']  # uint8 HxWxC
    preprocessed_b64 = ndarray_to_b64(preprocessed_display)

    # Model tensor: exact test_transform from notebook
    test_result = test_transform(image=cropped)
    tensor = test_result['image']  # float32 CxHxW, normalized

    return {
        'quality_score': quality_score,
        'passed_gate': passed_gate,
        'original_b64': original_b64,
        'preprocessed_b64': preprocessed_b64,
        'tensor': tensor,
    }


def ndarray_to_b64(img_rgb: np.ndarray) -> str:
    """Convert RGB numpy array (uint8) to base64 JPEG string."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buffer).decode('utf-8')
