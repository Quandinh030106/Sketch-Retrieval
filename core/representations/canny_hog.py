#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Representation 1 (Handcrafted Computer Vision): Canny Edge + HOG Descriptor.

Implemented with pure OpenCV primitives (Canny, Sobel, moments/HuMoments) + NumPy
Dalal-Triggs HOG (bilinear 9-bin orientation histogram, 16x16 cells, 2x2 L2-Hys blocks),
so it works across OpenCV 4.x and 5.x without needing skimage or cv2.HOGDescriptor.
"""

import cv2
import numpy as np
from PIL import Image

from core.representations.base import BaseRepresentation


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


def _compute_hog(
    gray_img: np.ndarray,
    cell_size: int = 16,
    block_cells: int = 2,
    num_bins: int = 9,
) -> np.ndarray:
    """
    Compute unsigned (0..180 deg) Dalal-Triggs HOG with bilinear orientation binning
    and 2x2 block L2-Hys normalization.
    For 128x128 input with cell_size=16, block_cells=2, num_bins=9:
      cells = 8x8 -> blocks = 7x7 -> 7 * 7 * 4 * 9 = 1764 dims.
    """
    img_f = gray_img.astype(np.float32) / 255.0
    gx = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    angle = (np.rad2deg(np.arctan2(gy, gx)) % 180.0).astype(np.float32)

    h, w = img_f.shape
    n_cy = h // cell_size
    n_cx = w // cell_size
    bin_width = 180.0 / float(num_bins)

    # Bilinear orientation interpolation into unsigned bins [0..num_bins-1]
    bin_pos = angle / bin_width
    bin_low = np.floor(bin_pos).astype(np.int32) % num_bins
    bin_high = (bin_low + 1) % num_bins
    w_high = bin_pos - np.floor(bin_pos)
    w_low = 1.0 - w_high

    cell_hist = np.zeros((n_cy, n_cx, num_bins), dtype=np.float32)
    for cy in range(n_cy):
        y0, y1 = cy * cell_size, (cy + 1) * cell_size
        for cx in range(n_cx):
            x0, x1 = cx * cell_size, (cx + 1) * cell_size
            m_patch = mag[y0:y1, x0:x1]
            bl = bin_low[y0:y1, x0:x1]
            bh = bin_high[y0:y1, x0:x1]
            wl = m_patch * w_low[y0:y1, x0:x1]
            wh = m_patch * w_high[y0:y1, x0:x1]
            hist = np.bincount(bl.ravel(), weights=wl.ravel(), minlength=num_bins) + np.bincount(
                bh.ravel(), weights=wh.ravel(), minlength=num_bins
            )
            cell_hist[cy, cx] = hist.astype(np.float32)

    # Overlapping block normalization (L2-Hys)
    blocks = []
    eps = 1e-6
    for by in range(n_cy - block_cells + 1):
        for bx in range(n_cx - block_cells + 1):
            blk = cell_hist[by : by + block_cells, bx : bx + block_cells].ravel()
            blk = blk / np.sqrt(float(np.sum(blk * blk)) + eps)
            blk = np.clip(blk, 0.0, 0.2)
            blk = blk / np.sqrt(float(np.sum(blk * blk)) + eps)
            blocks.append(blk)

    return np.concatenate(blocks, axis=0).astype(np.float32)


class CannyHOGRepresentation(BaseRepresentation):
    """Handcrafted Edge-Shape representation combining Canny edges and HOG."""

    key = "canny_hog"
    display_name = "Canny + HOG (Handcrafted CV)"
    category = "Handcrafted Edge & Gradient"
    description = (
        "Auto-Canny edge map + HOG (128x128, 16x16 cells, 9 bins, L2-Hys blocks) "
        "+ 8x8 spatial edge density grid + log Hu Moments."
    )

    def __init__(self, image_size: int = 128, cell_size: int = 16, grid_size: int = 8) -> None:
        self.image_size = image_size
        self.cell_size = cell_size
        self.grid_size = grid_size
        n_cells = image_size // cell_size
        n_blocks = (n_cells - 1) * (n_cells - 1)
        hog_dim = n_blocks * 4 * 9
        self.feature_dim = hog_dim + (grid_size * grid_size) + 7

    @staticmethod
    def _tight_crop_sketch(pil_img: Image.Image, target_size: int, pad_ratio: float = 0.08) -> np.ndarray:
        if pil_img.mode == "RGBA":
            bg = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
            rgb = np.array(Image.alpha_composite(bg, pil_img).convert("RGB"), dtype=np.uint8)
        else:
            rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        inv = (255 - gray).astype(np.uint8)
        coords = cv2.findNonZero((inv > 30).astype(np.uint8))
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            crop = inv[y : y + h, x : x + w]
            side = max(w, h)
            pad = max(int(side * pad_ratio), 4)
            canvas = np.zeros((side + 2 * pad, side + 2 * pad), dtype=np.uint8)
            ox = pad + (side - w) // 2
            oy = pad + (side - h) // 2
            canvas[oy : oy + h, ox : ox + w] = crop
            resized = cv2.resize(canvas, (target_size, target_size), interpolation=cv2.INTER_AREA)
        else:
            resized = cv2.resize(inv, (target_size, target_size), interpolation=cv2.INTER_AREA)

        _, binary = cv2.threshold(resized, 35, 255, cv2.THRESH_BINARY)
        return binary

    @staticmethod
    def _photo_to_canny(pil_img: Image.Image, target_size: int, sigma: float = 0.33) -> np.ndarray:
        rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        resized = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        v = float(np.median(blurred))
        lower = int(max(0, (1.0 - sigma) * v))
        upper = int(min(255, (1.0 + sigma) * v))
        if upper <= lower:
            lower, upper = 50, 150
        return cv2.Canny(blurred, lower, upper)

    def _extract_from_edge_map(self, edge_map: np.ndarray) -> np.ndarray:
        hog_input = cv2.GaussianBlur(edge_map, (3, 3), 0.8)
        hog_vec = _l2_normalize(_compute_hog(hog_input, cell_size=self.cell_size))

        g = self.grid_size
        cell_h = self.image_size // g
        cell_w = self.image_size // g
        binary_01 = (edge_map > 0).astype(np.float32)
        grid_feats = np.zeros((g, g), dtype=np.float32)
        for r in range(g):
            for c in range(g):
                patch = binary_01[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
                grid_feats[r, c] = float(patch.mean())
        grid_vec = _l2_normalize(grid_feats.reshape(-1))

        moments = cv2.moments(binary_01)
        hu = cv2.HuMoments(moments).reshape(-1)
        hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
        hu_vec = _l2_normalize(hu_log.astype(np.float32))

        combined = np.concatenate([0.75 * hog_vec, 0.20 * grid_vec, 0.05 * hu_vec], axis=0)
        return _l2_normalize(combined)

    def encode_gallery_image(self, image: Image.Image) -> np.ndarray:
        edges = self._photo_to_canny(image, self.image_size)
        return self._extract_from_edge_map(edges)

    def encode_query_image(self, image: Image.Image) -> np.ndarray:
        sketch_edges = self._tight_crop_sketch(image, self.image_size)
        return self._extract_from_edge_map(sketch_edges)
