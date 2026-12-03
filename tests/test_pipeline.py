#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit & Integration Tests for CS232 TH2 Sketch-Based Image Retrieval System
(5 confusable architectural classes, Hit@5, self-exclusion, representations).
"""

import csv
import json
import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.metrics import evaluate_ranking_for_query, evaluate_representation
from core.representations.canny_hog import CannyHOGRepresentation
from core.sbir_arch import SketchCVPreprocessor

EXPECTED_CLASSES = {"castle", "skyscraper", "church", "door", "cabin"}


class TestDatasetIntegrity(unittest.TestCase):
    def setUp(self) -> None:
        self.data_dir = PROJECT_ROOT / "data"
        with open(self.data_dir / "ground_truth.json", "r", encoding="utf-8") as f:
            self.gt = json.load(f)

    def test_gallery_and_query_counts(self) -> None:
        gallery = sorted((self.data_dir / "gallery").glob("*.*"))
        queries = sorted((self.data_dir / "queries").glob("*.*"))
        self.assertEqual(len(gallery), 50)
        self.assertEqual(len(queries), 10)
        self.assertEqual(self.gt["gallery_size"], 50)
        self.assertEqual(self.gt["num_queries"], 10)
        self.assertEqual(self.gt["num_classes"], 5)

    def test_five_classes_and_no_leakage(self) -> None:
        gallery_ids = {p.stem for p in (self.data_dir / "gallery").glob("*.*")}
        simple = self.gt["simple_id_map"]
        self.assertEqual(len(simple), 10)
        for q_id, rel_ids in simple.items():
            self.assertEqual(len(rel_ids), 10)
            self.assertEqual(len(set(rel_ids)), 10)
            for gid in rel_ids:
                self.assertIn(gid, gallery_ids)

        with open(self.data_dir / "metadata.csv", "r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 60)
        g_classes = {r["class_name"] for r in rows if r["role"] == "gallery_photo"}
        q_classes = {r["class_name"] for r in rows if r["role"] == "query_sketch"}
        self.assertEqual(g_classes, EXPECTED_CLASSES)
        self.assertEqual(q_classes, EXPECTED_CLASSES)

        gallery_insts = {r["source_instance_id"] for r in rows if r["role"] == "gallery_photo"}
        query_insts = {r["source_instance_id"] for r in rows if r["role"] == "query_sketch"}
        self.assertEqual(len(gallery_insts & query_insts), 0)


class TestMetricsAndRepresentations(unittest.TestCase):
    def test_hit_at_5_and_self_exclusion(self) -> None:
        g_ids = ["img_001", "img_002", "img_003", "img_004", "img_005", "img_006"]
        g_feats = np.eye(6, dtype=np.float32)
        q_ids = ["q_01", "q_02"]
        # q_01 matches img_001 identically -> must be excluded if marked in exclude_gallery_ids!
        # q_02 has strictly lowest similarity to img_001 -> img_001 lands at rank 6 (outside Top-5)
        q_feats = np.array(
            [
                g_feats[0],
                np.array([0.01, 0.2, 0.3, 0.4, 0.5, 0.9], dtype=np.float32),
            ],
            dtype=np.float32,
        )
        gt = {
            "q_01": ["img_001", "img_002"],
            "q_02": ["img_001"],  # rank 6 -> miss in Top-5
        }
        res = evaluate_representation(
            query_feats=q_feats,
            query_ids=q_ids,
            gallery_feats=g_feats,
            gallery_ids=g_ids,
            ground_truth=gt,
            top_k=5,
            exclude_gallery_ids={"q_01": {"img_001"}},
        )
        self.assertNotIn("img_001", res["per_query"][0]["top_k_ids"])
        self.assertEqual(res["per_query"][0]["Hit@5"], 100.0)
        self.assertEqual(res["per_query"][1]["Hit@5"], 0.0)
        self.assertEqual(res["summary"]["Hit@5_count"], 1)
        self.assertEqual(res["summary"]["Hit@5_str"], "1/2")
        self.assertEqual(res["summary"]["Hit@5"], 50.0)

    def test_canny_hog_extractor_shape_and_norm(self) -> None:
        rep = CannyHOGRepresentation()
        g_path = sorted((PROJECT_ROOT / "data" / "gallery").glob("*.*"))[0]
        q_path = sorted((PROJECT_ROOT / "data" / "queries").glob("*.*"))[0]
        with Image.open(g_path) as gim, Image.open(q_path) as qim:
            gf = rep.encode_gallery_image(gim)
            qf = rep.encode_query_image(qim)
        self.assertEqual(gf.shape, (rep.feature_dim,))
        self.assertEqual(qf.shape, (rep.feature_dim,))
        self.assertTrue(np.all(np.isfinite(gf)))
        self.assertTrue(np.all(np.isfinite(qf)))
        self.assertAlmostEqual(float(np.linalg.norm(gf)), 1.0, places=4)
        self.assertAlmostEqual(float(np.linalg.norm(qf)), 1.0, places=4)

    def test_sketch_preprocessor_rgba_safe(self) -> None:
        prep = SketchCVPreprocessor(target_size=224)
        rgba = Image.new("RGBA", (120, 120), (255, 255, 255, 0))
        out = prep(rgba)
        self.assertEqual(out.size, (224, 224))
        self.assertEqual(out.mode, "RGB")


if __name__ == "__main__":
    unittest.main()
