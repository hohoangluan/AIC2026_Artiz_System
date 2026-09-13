"""
frame_skip.py -- cheap CPU preprocessing, ported from an earlier local
Paddle+VietOCR pipeline's engine.py + preprocessor.py (retired, see memory
ocr_v2-package-refactor)

All frame-skip heuristics (blank, blur, near-duplicate pHash) were removed:
blank/blur skip harm was never measured before being enabled, and the
similarity (pHash) skip measurably corrupted OCR at scale (see memory) --
pHash on the WHOLE frame is dominated by static background (banner/photo)
even when the on-screen text changes, and because the chain only compares
each frame to the ONE before it, a single false match propagates a stale
OCR result forward indefinitely (batch1: 1,028 shots, ~22% of frames
affected, one chain 85 frames long). Every frame is now OCR'd. Only the
CLAHE/news-band preprocessing remains.
"""

from __future__ import annotations

import cv2
import numpy as np


def read_frame(image_path: str) -> np.ndarray | None:
    return cv2.imread(image_path)


def apply_clahe(bgr: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """CLAHE on luminance only (YCrCb) -- helps dark lifelog footage / washed-out broadcasts."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def crop_news_bands(
    bgr: np.ndarray, top_pct: float = 0.12, bottom_pct: float = 0.28, band_ratio: float = 2.0
) -> np.ndarray:
    """
    Crop to the top/bottom strip if it has news-ticker-like edge energy far
    above the mid-frame; otherwise return the frame unchanged (safe default
    for lifelog / signage / scene text where text can be anywhere).
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h = gray.shape[0]
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    row_energy = np.mean(np.abs(sobelx), axis=1)

    top_end = max(1, int(h * top_pct))
    bot_start = min(h - 1, int(h * (1.0 - bottom_pct)))
    mid_energy = np.mean(row_energy[top_end:bot_start]) + 1e-6

    bands = []
    if np.mean(row_energy[:top_end]) / mid_energy >= band_ratio:
        bands.append((0, top_end))
    if np.mean(row_energy[bot_start:]) / mid_energy >= band_ratio:
        bands.append((bot_start, h))

    if not bands:
        return bgr
    strips = [bgr[r0:r1, :] for r0, r1 in bands]
    return np.vstack(strips) if len(strips) > 1 else strips[0]


def preprocess(bgr: np.ndarray) -> np.ndarray:
    return crop_news_bands(apply_clahe(bgr))
