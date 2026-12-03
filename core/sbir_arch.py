#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone architecture & CV preprocessor definitions for Asymmetric Hybrid LoRA-CLIP.
Allows TH2 to run independently on any machine or Hugging Face Space without requiring
the external CS331 repository directory on disk.
"""

import copy
import math
from dataclasses import dataclass
from typing import Tuple
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP_MEAN: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class SBIRConfig:
    """Minimal configuration dataclass compatible with pickled CS331 checkpoints."""
    dataset_name: str = "sketchy"
    data_root: str = "data/sketchy"
    photo_subdir: str = "photo"
    sketch_subdir: str = "splitted_sketches"
    canonical_tx: str = "tx_000000000000"
    split_protocol: str = "split2"
    image_size: int = 224
    pad_ratio: float = 0.08
    min_contour_area: float = 15.0
    min_stroke_density: float = 0.001
    enable_morph: bool = False
    morph_prob: float = 0.5
    enable_random_erase: bool = False
    erase_prob: float = 0.5
    erase_scale: Tuple[float, float] = (0.02, 0.15)
    erase_ratio: Tuple[float, float] = (0.3, 3.3)
    enable_partial_mask: bool = False
    partial_prob: float = 0.35
    enable_stroke_noise: bool = False
    noise_prob: float = 0.25
    clip_backbone: str = "ViT-B/32"
    embed_dim: int = 512
    bottleneck_dim: int = 256
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: Tuple[str, ...] = ("out_proj",)
    res_scale: float = 0.2
    unfreeze_sketch_ln: bool = True
    enable_patch_pooling: bool = True
    patch_pool_weight: float = 0.3


class SketchCVPreprocessor:
    """Alpha-safe contour-filtered tight-crop + 1:1 symmetric white padding for sketches."""

    def __init__(
        self,
        target_size: int = 224,
        pad_ratio: float = 0.08,
        min_contour_area: float = 15.0,
        min_stroke_density: float = 0.001,
    ) -> None:
        self.target_size = target_size
        self.pad_ratio = pad_ratio
        self.min_contour_area = min_contour_area
        self.min_stroke_density = min_stroke_density

    @staticmethod
    def to_clean_sketch_rgb(pil_img: Image.Image) -> np.ndarray:
        if pil_img.mode == "RGBA":
            canvas = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(canvas, pil_img).convert("RGB")
            return np.array(composited, dtype=np.uint8)
        return np.array(pil_img.convert("RGB"), dtype=np.uint8)

    def tight_crop_and_symmetric_pad(self, img_rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        inv = (255 - gray).astype(np.uint8)
        binary = (inv > 30).astype(np.uint8)

        total_pixels = binary.shape[0] * binary.shape[1]
        active_pixels = int(np.count_nonzero(binary))
        if active_pixels / max(total_pixels, 1) < self.min_stroke_density:
            return cv2.resize(img_rgb, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidate_items = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= self.min_contour_area:
                x, y, w, h = cv2.boundingRect(cnt)
                candidate_items.append({
                    "area": area,
                    "box": (x, y, x + w, y + h),
                    "center": (x + w / 2.0, y + h / 2.0),
                })

        if not candidate_items:
            coords = cv2.findNonZero(binary)
            if coords is None:
                return cv2.resize(img_rgb, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)
            x, y, w, h = cv2.boundingRect(coords)
            valid_boxes = [(x, y, x + w, y + h)]
        else:
            candidate_items.sort(key=lambda item: item["area"], reverse=True)
            max_area = candidate_items[0]["area"]
            main_items = [candidate_items[0]]
            main_box = list(candidate_items[0]["box"])
            for item in candidate_items[1:]:
                if item["area"] >= 0.12 * max_area:
                    main_items.append(item)
                    main_box[0] = min(main_box[0], item["box"][0])
                    main_box[1] = min(main_box[1], item["box"][1])
                    main_box[2] = max(main_box[2], item["box"][2])
                    main_box[3] = max(main_box[3], item["box"][3])
                else:
                    cx, cy = item["center"]
                    dx = max(main_box[0] - cx, 0, cx - main_box[2])
                    dy = max(main_box[1] - cy, 0, cy - main_box[3])
                    if math.sqrt(dx * dx + dy * dy) < 35.0:
                        main_items.append(item)
                        main_box[0] = min(main_box[0], item["box"][0])
                        main_box[1] = min(main_box[1], item["box"][1])
                        main_box[2] = max(main_box[2], item["box"][2])
                        main_box[3] = max(main_box[3], item["box"][3])
            valid_boxes = [it["box"] for it in main_items]

        min_x = min(b[0] for b in valid_boxes)
        min_y = min(b[1] for b in valid_boxes)
        max_x = max(b[2] for b in valid_boxes)
        max_y = max(b[3] for b in valid_boxes)

        crop_w = max(max_x - min_x, 1)
        crop_h = max(max_y - min_y, 1)
        cropped = img_rgb[min_y:max_y, min_x:max_x]

        max_side = max(crop_w, crop_h)
        margin = int(round(max_side * self.pad_ratio))
        square_side = max_side + 2 * margin
        pad_top = (square_side - crop_h) // 2
        pad_bottom = square_side - crop_h - pad_top
        pad_left = (square_side - crop_w) // 2
        pad_right = square_side - crop_w - pad_left

        return cv2.copyMakeBorder(
            cropped,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )

    def __call__(self, pil_img: Image.Image) -> Image.Image:
        rgb = self.to_clean_sketch_rgb(pil_img)
        padded = self.tight_crop_and_symmetric_pad(rgb)
        resized = cv2.resize(padded, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)
        return Image.fromarray(resized)


class LowRankLinearAdapter(nn.Module):
    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.lora_A = nn.Parameter(
            torch.randn(rank, base_linear.in_features, dtype=base_linear.weight.dtype)
            * (1.0 / math.sqrt(rank))
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base_linear.out_features, rank, dtype=base_linear.weight.dtype)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        delta = (x.to(self.lora_A.dtype) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling
        return base_out + delta.to(base_out.dtype)


class BottleneckResidualAdapter(nn.Module):
    def __init__(self, embed_dim: int = 512, bottleneck_dim: int = 256, res_scale: float = 0.2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, bottleneck_dim)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(bottleneck_dim, embed_dim)
        self.res_scale = res_scale
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        residual = self.fc2(self.act(self.fc1(x_fp32)))
        return F.normalize(x_fp32 + self.res_scale * residual, dim=-1)


class SpatialAttentionPool(nn.Module):
    def __init__(self, embed_dim: int = 512) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.proj = nn.Linear(embed_dim, embed_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        scores = (patch_tokens @ self.query.transpose(-1, -2)).squeeze(-1)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (patch_tokens * weights).sum(dim=1)
        return self.proj(pooled)


class AsymmetricHybridLoRACLIP(nn.Module):
    """Standalone Asymmetric Dual-Encoder for inference and evaluation."""

    def __init__(
        self,
        clip_model: nn.Module,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_targets: Tuple[str, ...] = ("out_proj",),
        embed_dim: int = 512,
        bottleneck_dim: int = 256,
        res_scale: float = 0.2,
        unfreeze_sketch_ln: bool = True,
        enable_patch_pooling: bool = True,
        patch_pool_weight: float = 0.3,
    ) -> None:
        super().__init__()
        self.enable_patch_pooling = enable_patch_pooling
        self.patch_pool_weight = patch_pool_weight
        self.embed_dim = embed_dim

        self.frozen_visual = copy.deepcopy(clip_model.visual).eval()
        for p in self.frozen_visual.parameters():
            p.requires_grad = False

        self.sketch_visual = clip_model.visual
        for p in self.sketch_visual.parameters():
            p.requires_grad = False

        self.lora_modules = nn.ModuleList()
        if hasattr(self.sketch_visual, "transformer"):
            for block in self.sketch_visual.transformer.resblocks:
                if unfreeze_sketch_ln:
                    for m in block.modules():
                        if isinstance(m, nn.LayerNorm):
                            for p in m.parameters():
                                p.requires_grad = True
                candidate_modules = []
                if hasattr(block, "attn"):
                    candidate_modules.append(block.attn)
                if hasattr(block, "mlp"):
                    candidate_modules.append(block.mlp)
                for parent_mod in candidate_modules:
                    for target_name in lora_targets:
                        if hasattr(parent_mod, target_name):
                            orig_linear = getattr(parent_mod, target_name)
                            if isinstance(orig_linear, nn.Linear):
                                lora_mod = LowRankLinearAdapter(
                                    orig_linear, rank=lora_rank, alpha=lora_alpha
                                )
                                self.lora_modules.append(lora_mod)

                                def _make_hook(l_mod):
                                    def _hook(module, args, output):
                                        x_in = args[0]
                                        delta = (
                                            x_in.to(l_mod.lora_A.dtype)
                                            @ l_mod.lora_A.t()
                                            @ l_mod.lora_B.t()
                                        ) * l_mod.scaling
                                        return output + delta.to(output.dtype)
                                    return _hook

                                orig_linear.register_forward_hook(_make_hook(lora_mod))

        self.spatial_pooler = SpatialAttentionPool(embed_dim) if enable_patch_pooling else None
        self.sketch_adapter = BottleneckResidualAdapter(embed_dim, bottleneck_dim, res_scale)
        self.photo_adapter = BottleneckResidualAdapter(embed_dim, bottleneck_dim, res_scale)
        self.text_adapter = BottleneckResidualAdapter(embed_dim, bottleneck_dim, res_scale)

    @staticmethod
    def _extract_dual_tokens(visual: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dtype = visual.conv1.weight.dtype
        x = x.to(dtype)
        x = visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls_pad = torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([visual.class_embedding.to(x.dtype) + cls_pad, x], dim=1)
        x = x + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = visual.transformer(x)
        x = x.permute(1, 0, 2)
        cls_token = visual.ln_post(x[:, 0, :])
        patch_tokens = visual.ln_post(x[:, 1:, :])
        if visual.proj is not None:
            cls_token = cls_token @ visual.proj
            patch_tokens = patch_tokens @ visual.proj
        return cls_token.float(), patch_tokens.float()

    @torch.no_grad()
    def encode_frozen_visual(self, img_tensor: torch.Tensor) -> torch.Tensor:
        dtype = (
            self.frozen_visual.conv1.weight.dtype
            if hasattr(self.frozen_visual, "conv1")
            else next(self.frozen_visual.parameters()).dtype
        )
        feat = self.frozen_visual(img_tensor.to(dtype)).float()
        return F.normalize(feat, dim=-1)

    def encode_sketch(self, sketch_tensor: torch.Tensor) -> torch.Tensor:
        if self.enable_patch_pooling and self.spatial_pooler is not None and hasattr(self.sketch_visual, "conv1"):
            cls_feat, patch_feats = self._extract_dual_tokens(self.sketch_visual, sketch_tensor)
            pooled_patch = self.spatial_pooler(patch_feats)
            fused_feat = F.normalize(cls_feat + self.patch_pool_weight * pooled_patch, dim=-1)
            return self.sketch_adapter(fused_feat)

        dtype = (
            self.sketch_visual.conv1.weight.dtype
            if hasattr(self.sketch_visual, "conv1")
            else next(self.sketch_visual.parameters()).dtype
        )
        raw_feat = self.sketch_visual(sketch_tensor.to(dtype)).float()
        return self.sketch_adapter(F.normalize(raw_feat, dim=-1))

    def encode_photo(self, photo_tensor: torch.Tensor) -> torch.Tensor:
        return self.photo_adapter(self.encode_frozen_visual(photo_tensor))
