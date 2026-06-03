#!/usr/bin/env python3
"""
Entry point for the Redrob Hackathon candidate ranking system.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Constraints satisfied:
    - CPU only (no GPU, no LLM API calls)
    - ≤16 GB RAM
    - ≤5 minutes wall-clock runtime
    - Produces exactly 100 rows + header in UTF-8 CSV
    - Scores are monotonically non-increasing with rank
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

# Ensure project root is on PYTHONPATH when running from any directory
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import run_pipeline


def load_candidates(path: str):
    """Stream candidates from a JSONL file."""
    candidates = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    return candidates


def write_submission(results, out_path: str) -> None:
    """Write submission CSV with required columns in required order."""
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["candidate_id", "rank", "score", "reasoning"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()
        writer.writerows(results)


def validate_submission(results, all_ids: set) -> None:
    """Raise ValueError on any spec violation."""
    if len(results) != 100:
        raise ValueError(f"Expected 100 results, got {len(results)}")

    ranks = [r["rank"] for r in results]
    if sorted(ranks) != list(range(1, 101)):
        raise ValueError("Ranks must be integers 1-100, each exactly once")

    ids = [r["candidate_id"] for r in results]
    if len(set(ids)) != 100:
        raise ValueError("Duplicate candidate_ids in submission")

    for cid in ids:
        if cid not in all_ids:
            raise ValueError(f"Unknown candidate_id: {cid}")

    scores = [r["score"] for r in results]
    for i in range(1, len(scores)):
        if scores[i] > scores[i - 1] + 1e-9:
            raise ValueError(
                f"Scores not monotone non-increasing at rank {i+1}: "
                f"{scores[i-1]} → {scores[i]}"
            )

    print("[validate] Submission passes all format checks.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Redrob candidate ranker")
    parser.add_argument(
        "--candidates", required=True,
        help="Path to candidates.jsonl"
    )
    parser.add_argument(
        "--out", default="submission.csv",
        help="Output CSV path (default: submission.csv)"
    )
    args = parser.parse_args()

    t_start = time.time()
    print(f"[rank] Loading candidates from {args.candidates}…", file=sys.stderr)
    candidates = load_candidates(args.candidates)
    all_ids = {c["candidate_id"] for c in candidates}
    print(f"[rank] Loaded {len(candidates):,} candidates in {time.time()-t_start:.1f}s",
          file=sys.stderr)

    results = run_pipeline(candidates)
    validate_submission(results, all_ids)
    write_submission(results, args.out)

    elapsed = time.time() - t_start
    print(f"[rank] Done. Submission written to {args.out} in {elapsed:.1f}s total.",
          file=sys.stderr)

    # Print top-10 summary to stdout for quick inspection
    print(f"\n{'Rank':<5} {'Score':<8} {'ID':<16} {'Title':<40} {'Company':<25}")
    print("-" * 100)
    cand_map = {c["candidate_id"]: c for c in candidates}
    for r in results[:10]:
        cand = cand_map[r["candidate_id"]]
        print(
            f"{r['rank']:<5} {r['score']:<8.4f} {r['candidate_id']:<16} "
            f"{cand['profile']['current_title'][:39]:<40} "
            f"{cand['profile']['current_company'][:24]:<25}"
        )


if __name__ == "__main__":
    main()
