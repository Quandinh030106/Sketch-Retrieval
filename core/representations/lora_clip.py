#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Representation 2 (Trained Domain-Adapted Deep Model): Asymmetric Hybrid LoRA-CLIP.

Standalone loader using `core.sbir_arch`. Resolves checkpoint in priority order:
  1. Explicit `checkpoint_path` argument
  2. `<TH2>/checkpoints/best_seco_lora_clip.pt`
  3. `D:\\PROJECTS\\Sketch-to-Image Retrieval\\outputs\\checkpoints\\best_seco_lora_clip.pt`
  4. Hugging Face Hub (`quan030106/sketchy_photos`, file `best_seco_lora_clip.pt`)
"""

import sys
import types
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import clip

from core.representations.base import BaseRepresentation
from core.sbir_arch import (
    AsymmetricHybridLoRACLIP,
    CLIP_MEAN,
    CLIP_STD,
    SBIRConfig,
    SketchCVPreprocessor,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SBIR_REPO = Path(r"D:\PROJECTS\Sketch-to-Image Retrieval")


def _install_unpickle_config_shim() -> None:
    """
    CS331 checkpoints pickled `src.config.SBIRConfig`. If the external CS331
    repository is absent (e.g. on HF Spaces or grading PC), register a lightweight
    module alias pointing `src.config.SBIRConfig` to `core.sbir_arch.SBIRConfig`.
    """
    if "src.config" not in sys.modules:
        src_pkg = sys.modules.get("src") or types.ModuleType("src")
        src_cfg = types.ModuleType("src.config")
        src_cfg.SBIRConfig = SBIRConfig  # type: ignore[attr-defined]
        src_pkg.config = src_cfg  # type: ignore[attr-defined]
        sys.modules["src"] = src_pkg
        sys.modules["src.config"] = src_cfg


def resolve_checkpoint_path(
    checkpoint_path: Optional[Path] = None,
    sbir_repo: Optional[Path] = None,
    allow_hf_download: bool = True,
) -> Path:
    candidates = []
    if checkpoint_path is not None:
        candidates.append(Path(checkpoint_path))
    candidates.append(PROJECT_ROOT / "checkpoints" / "best_seco_lora_clip.pt")
    repo_root = Path(sbir_repo) if sbir_repo else DEFAULT_SBIR_REPO
    candidates.append(repo_root / "outputs" / "checkpoints" / "best_seco_lora_clip.pt")

    for p in candidates:
        if p.exists() and p.is_file():
            return p

    if allow_hf_download:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id="quan030106/sketchy_photos",
                filename="best_seco_lora_clip.pt",
                repo_type="dataset",
            )
            return Path(downloaded)
        except Exception as exc:
            raise FileNotFoundError(
                f"Checkpoint not found locally ({candidates}) and HuggingFace download failed: {exc}"
            ) from exc

    raise FileNotFoundError(f"Trained checkpoint not found in: {candidates}")


class LoRACLIPRepresentation(BaseRepresentation):
    """Trained Asymmetric Hybrid LoRA-CLIP representation from the CS331 SBIR project."""

    key = "lora_clip"
    display_name = "Trained Asymmetric LoRA-CLIP"
    category = "Deep Domain-Adapted (Spatial + Adapter)"
    description = (
        "Trained Asymmetric Dual-Encoder (best_seco_lora_clip.pt): SketchCVPreprocessor "
        "+ Fine-tuned ViT-B/32 LayerNorm + Spatial Patch-Token Attention Pool + Bottleneck Residual Adapters."
    )
    feature_dim = 512

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        sbir_repo: Optional[Path] = None,
        device: Optional[str] = None,
        allow_hf_download: bool = True,
        key_override: Optional[str] = None,
        display_name_override: Optional[str] = None,
    ) -> None:
        if key_override:
            self.key = key_override
        if display_name_override:
            self.display_name = display_name_override

        self.checkpoint_path = resolve_checkpoint_path(
            checkpoint_path=checkpoint_path,
            sbir_repo=sbir_repo,
            allow_hf_download=allow_hf_download,
        )

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        _install_unpickle_config_shim()
        ckpt = torch.load(str(self.checkpoint_path), map_location=self.device, weights_only=False)
        cfg = ckpt.get("config", SBIRConfig())
        self.epoch = ckpt.get("epoch", "unknown")

        clip_model, _ = clip.load(cfg.clip_backbone, device=self.device, jit=False)
        self.model = AsymmetricHybridLoRACLIP(
            clip_model=clip_model.float(),
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_targets=cfg.lora_targets,
            embed_dim=getattr(cfg, "embed_dim", 512),
            bottleneck_dim=getattr(cfg, "bottleneck_dim", 256),
            res_scale=getattr(cfg, "res_scale", 0.2),
            unfreeze_sketch_ln=getattr(cfg, "unfreeze_sketch_ln", True),
            enable_patch_pooling=getattr(cfg, "enable_patch_pooling", True),
            patch_pool_weight=getattr(cfg, "patch_pool_weight", 0.3),
        ).to(self.device)

        state = ckpt["model_state"]
        self.model.sketch_adapter.load_state_dict(state["sketch_adapter"])
        self.model.photo_adapter.load_state_dict(state["photo_adapter"])
        self.model.text_adapter.load_state_dict(state["text_adapter"])
        self.model.sketch_visual.load_state_dict(state["sketch_visual"])
        if self.model.spatial_pooler is not None and "spatial_pooler" in state:
            self.model.spatial_pooler.load_state_dict(state["spatial_pooler"])
        self.model.eval()

        normalize = T.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
        self.photo_transform = T.Compose([
            T.Resize((cfg.image_size, cfg.image_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            normalize,
        ])
        self.sketch_transform = T.Compose([
            SketchCVPreprocessor(
                target_size=cfg.image_size,
                pad_ratio=getattr(cfg, "pad_ratio", 0.08),
                min_contour_area=getattr(cfg, "min_contour_area", 15.0),
            ),
            T.ToTensor(),
            normalize,
        ])

    @torch.no_grad()
    def encode_gallery_image(self, image: Image.Image) -> np.ndarray:
        tensor = self.photo_transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        feat = self.model.encode_photo(tensor).float()
        feat = F.normalize(feat, dim=-1)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_query_image(self, image: Image.Image) -> np.ndarray:
        tensor = self.sketch_transform(image).unsqueeze(0).to(self.device)
        feat = self.model.encode_sketch(tensor).float()
        feat = F.normalize(feat, dim=-1)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)
