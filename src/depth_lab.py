from __future__ import annotations

import random
import cv2
import numpy as np
import torch
from PIL import Image

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def to_uint8(img: np.ndarray) -> np.ndarray:

    img = np.asarray(img)
    if img.dtype == np.uint8:
        return img
    if img.max() <= 1.0:
        img = img * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)

def resize_image(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:

    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

def affine_align(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:

    x = pred[mask].astype(np.float64)
    y = gt[mask].astype(np.float64)
    if x.size < 10:
        return pred.astype(np.float64)
    A = np.vstack([x, np.ones_like(x)]).T
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return a * pred.astype(np.float64) + b

def valid_mask(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.isfinite(gt) & np.isfinite(pred)

def compute_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, float]:

    p = pred[mask].astype(np.float64)
    g = gt[mask].astype(np.float64)
    if p.size < 10:
        return {k: float("nan") for k in ("mae", "rmse", "delta1", "spearman", "n")}
    err = p - g
    ps = np.maximum(p, 1e-6)
    gs = np.maximum(g, 1e-6)
    delta = np.maximum(ps / gs, gs / ps)
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "delta1": float(np.mean(delta < 1.25)),
        "spearman": float(_spearman(p, g)),
        "n": int(p.size),
    }

def _spearman(a: np.ndarray, b: np.ndarray) -> float:

    ra = _rankdata(a)
    rb = _rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.linalg.norm(ra) * np.linalg.norm(rb)
    return float(np.dot(ra, rb) / denom) if denom > 0 else 0.0

def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(x, dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks

def stereo_bm(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    num_disparities: int = 64,
    block_size: int = 15,
) -> np.ndarray:

    num_disparities = max(16, (num_disparities // 16) * 16)
    block_size = block_size | 1
    stereo = cv2.StereoBM_create(numDisparities=num_disparities, blockSize=block_size)
    disp = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0
    return disp

def stereo_sgbm(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    num_disparities: int = 64,
    block_size: int = 7,
    p1: int = 8,
    p2: int = 32,
) -> np.ndarray:

    num_disparities = max(16, (num_disparities // 16) * 16)
    block_size = block_size | 1
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=p1 * 3 * block_size**2,
        P2=p2 * 3 * block_size**2,
        disp12MaxDiff=1,
        uniquenessRatio=8,
        speckleWindowSize=80,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    return stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0

def ground_plane_prior(
    shape: tuple[int, int],
    focal: float,
    camera_height: float,
    horizon: float,
    max_depth: float = 40.0,
) -> np.ndarray:

    h, w = shape
    v = np.arange(h, dtype=np.float64)[:, None] + 0.5
    z = np.minimum(focal * camera_height / np.maximum(v - horizon, 1e-3), max_depth)
    z[v <= horizon] = np.nan
    return np.repeat(z, w, axis=1)

class DepthAnything:

    MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"

    def __init__(self, model_id: str | None = None, device: str | None = None):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_id = model_id or self.MODEL_ID
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, rgb: np.ndarray) -> np.ndarray:

        img = Image.fromarray(to_uint8(rgb).astype(np.uint8))
        h, w = img.height, img.width
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        processed = self.processor.post_process_depth_estimation(
            out, target_sizes=[(h, w)]
        )[0]["predicted_depth"]
        return processed.detach().cpu().numpy().astype(np.float32)
