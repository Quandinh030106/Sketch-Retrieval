#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Abstract interface for image representation extractors.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List
import numpy as np
from PIL import Image


class BaseRepresentation(ABC):
    """Unified interface so any two image representations can be compared fairly."""

    key: str
    display_name: str
    category: str
    description: str
    feature_dim: int

    @abstractmethod
    def encode_gallery_image(self, image: Image.Image) -> np.ndarray:
        """Extract an L2-normalized 1D feature vector from a gallery RGB photo."""

    @abstractmethod
    def encode_query_image(self, image: Image.Image) -> np.ndarray:
        """Extract an L2-normalized 1D feature vector from a query sketch/image."""

    def encode_gallery(self, image_paths: List[Path]) -> np.ndarray:
        feats = []
        for p in image_paths:
            with Image.open(p) as im:
                feats.append(self.encode_gallery_image(im))
        return np.vstack(feats).astype(np.float32)

    def encode_queries(self, image_paths: List[Path]) -> np.ndarray:
        feats = []
        for p in image_paths:
            with Image.open(p) as im:
                feats.append(self.encode_query_image(im))
        return np.vstack(feats).astype(np.float32)
