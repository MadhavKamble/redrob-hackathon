"""
Multi-stage ranking pipeline orchestrator.
Stages:
  0 → Role exclusion        (100K → ~20K)
  1 → BM25 retrieval        (~20K → 2K)
  2 → Feature extraction    (2K → scored)
  3 → Reranking + top-100   (scored → 100)
"""

import sys
import time
from typing import List, Dict, Tuple

from src.stage0_filter import filter_stage0
from src.stage1_bm25 import retrieve_top_k
from src.stage2_features import extract_all_features
from src.scoring import compute_score
from src.reasoning import generate_reasoning

# ── Stage config ──────────────────────────────────────────────────────────────
BM25_K = 2000       # candidates kept after BM25
FINAL_K = 100       # submission requires exactly 100


def _log(msg: str) -> None:
    print(f"[pipeline] {msg}", file=sys.stderr, flush=True)


def run_pipeline(candidates: List[Dict]) -> List[Dict]:
    """
    Run all stages and return a list of 100 result dicts:
    {candidate_id, rank, score, reasoning}
    """
    t0 = time.time()

    # ── Stage 0 ───────────────────────────────────────────────────────────────
    _log(f"Stage 0: filtering {len(candidates):,} candidates by role/YOE…")
    pool = filter_stage0(candidates)
    _log(f"  → {len(pool):,} candidates remaining ({time.time()-t0:.1f}s)")

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    _log(f"Stage 1: BM25 retrieval (top {BM25_K})…")
    t1 = time.time()
    bm25_results: List[Tuple[Dict, float]] = retrieve_top_k(pool, k=BM25_K)
    _log(f"  → {len(bm25_results):,} candidates retrieved ({time.time()-t1:.1f}s)")

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    _log(f"Stage 2: extracting features for {len(bm25_results):,} candidates…")
    t2 = time.time()
    scored = []
    for candidate, bm25_score in bm25_results:
        feats = extract_all_features(candidate, bm25_score)
        score = compute_score(feats)
        scored.append((candidate, feats, score))
    _log(f"  → features extracted ({time.time()-t2:.1f}s)")

    # ── Stage 3 ───────────────────────────────────────────────────────────────
    _log("Stage 3: final reranking…")
    # Sort descending by score, break ties by candidate_id for determinism
    scored.sort(key=lambda x: (-x[2], x[0]["candidate_id"]))

    # Sanity-check: no honeypots should appear (score=0.0 from scoring.py)
    # Filter out zero-score candidates before taking top-100
    non_zero = [(c, f, s) for c, f, s in scored if s > 0.0]

    if len(non_zero) < FINAL_K:
        # Edge case: not enough non-zero-score candidates; include lowest-scoring ones
        non_zero = scored[:FINAL_K]

    top100 = non_zero[:FINAL_K]

    # ── Build output rows ─────────────────────────────────────────────────────
    results = []
    max_score = top100[0][2] if top100 else 1.0

    for rank_idx, (candidate, feats, score) in enumerate(top100, start=1):
        # Normalise scores so rank-1 = highest value, monotone non-increasing
        normalised_score = round(score / max(max_score, 1e-9), 6)
        reasoning = generate_reasoning(candidate, feats, rank_idx)
        results.append({
            "candidate_id": candidate["candidate_id"],
            "rank": rank_idx,
            "score": normalised_score,
            "reasoning": reasoning,
        })

    _log(f"Pipeline complete in {time.time()-t0:.1f}s. Top score: {results[0]['score']:.4f}")
    return results
