#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Retrieval evaluation metrics for CS232 TH2 (50 gallery images, 10 queries).
Supports:
  - Self-exclusion of identical query images if present in gallery
  - Top-5 saved results & Hit@5 (count/N and %)
  - Precision@1, Precision@3, Precision@5, Recall@5, MRR, and mAP
"""

from typing import Dict, List, Optional, Sequence, Set
import numpy as np


def evaluate_ranking_for_query(
    ranked_ids: Sequence[str],
    relevant_ids: Sequence[str],
) -> Dict[str, float]:
    """Compute retrieval metrics for a single ranked list of gallery IDs."""
    rel_set = set(relevant_ids)
    total_rel = len(rel_set)
    hits = [1.0 if gid in rel_set else 0.0 for gid in ranked_ids]

    p_at_1 = hits[0] if len(hits) >= 1 else 0.0
    p_at_3 = sum(hits[:3]) / min(3, len(hits)) if hits else 0.0
    p_at_5 = sum(hits[:5]) / min(5, len(hits)) if hits else 0.0
    hit_at_5 = 1.0 if sum(hits[:5]) >= 1.0 else 0.0
    r_at_5 = sum(hits[:5]) / max(total_rel, 1)

    mrr = 0.0
    for rank_idx, h in enumerate(hits, start=1):
        if h > 0:
            mrr = 1.0 / rank_idx
            break

    cum_hits = 0.0
    ap_sum = 0.0
    for rank_idx, h in enumerate(hits, start=1):
        if h > 0:
            cum_hits += 1.0
            ap_sum += cum_hits / rank_idx
    ap = ap_sum / max(total_rel, 1)

    return {
        "Hit@5": hit_at_5,
        "P@1": p_at_1,
        "P@3": p_at_3,
        "P@5": p_at_5,
        "R@5": r_at_5,
        "MRR": mrr,
        "AP": ap,
    }


def evaluate_representation(
    query_feats: np.ndarray,
    query_ids: Sequence[str],
    gallery_feats: np.ndarray,
    gallery_ids: Sequence[str],
    ground_truth: Dict[str, List[str]],
    top_k: int = 5,
    exclude_gallery_ids: Optional[Dict[str, Set[str]]] = None,
) -> Dict[str, object]:
    """
    Evaluate cosine-similarity retrieval across all queries.
    Automatically excludes self-matching gallery IDs if `exclude_gallery_ids`
    or matching query IDs exist inside gallery.
    """
    q_norm = query_feats / (np.linalg.norm(query_feats, axis=1, keepdims=True) + 1e-8)
    g_norm = gallery_feats / (np.linalg.norm(gallery_feats, axis=1, keepdims=True) + 1e-8)

    sim_matrix = q_norm @ g_norm.T  # (Q, G)
    per_query: List[Dict[str, object]] = []

    for q_idx, q_id in enumerate(query_ids):
        sims = sim_matrix[q_idx]
        order = np.argsort(-sims)

        excluded: Set[str] = {q_id}
        if exclude_gallery_ids and q_id in exclude_gallery_ids:
            excluded |= set(exclude_gallery_ids[q_id])

        ranked_ids = [gallery_ids[i] for i in order if gallery_ids[i] not in excluded]
        ranked_scores = [float(sims[i]) for i in order if gallery_ids[i] not in excluded]

        rel_ids = [gid for gid in ground_truth[q_id] if gid not in excluded]
        metrics = evaluate_ranking_for_query(ranked_ids, rel_ids)
        rel_set = set(rel_ids)

        per_query.append({
            "query_id": q_id,
            "excluded_ids": sorted(excluded & set(gallery_ids)),
            "top_k_ids": ranked_ids[:top_k],
            "top_k_scores": [round(s, 4) for s in ranked_scores[:top_k]],
            "top_k_hits": [gid in rel_set for gid in ranked_ids[:top_k]],
            "relevant_ids": rel_ids,
            **{k: round(v * 100.0, 2) for k, v in metrics.items()},
        })

    hit5_count = int(sum(1 for r in per_query if r["Hit@5"] > 0))
    total_q = len(per_query)
    summary = {
        "Hit@5_count": hit5_count,
        "num_queries": total_q,
        "Hit@5_str": f"{hit5_count}/{total_q}",
        "Hit@5": round(float(np.mean([r["Hit@5"] for r in per_query])), 2),
        "P@1": round(float(np.mean([r["P@1"] for r in per_query])), 2),
        "P@3": round(float(np.mean([r["P@3"] for r in per_query])), 2),
        "P@5": round(float(np.mean([r["P@5"] for r in per_query])), 2),
        "R@5": round(float(np.mean([r["R@5"] for r in per_query])), 2),
        "MRR": round(float(np.mean([r["MRR"] for r in per_query])), 2),
        "mAP": round(float(np.mean([r["AP"] for r in per_query])), 2),
    }
    return {"summary": summary, "per_query": per_query}
