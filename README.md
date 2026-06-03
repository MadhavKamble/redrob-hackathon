# Redrob Hackathon — Intelligent Candidate Discovery & Ranking

## Quick Start

```bash
pip install -r requirements.txt
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

Runtime: ~15-20 seconds on CPU. Well within the 5-minute constraint.

---

## System Architecture

Four-stage pipeline: 100,000 → ~31,000 → 2,000 → scored → top 100.

```
Stage 0  Role exclusion         100,000 → ~31,000   (~0.1s)
Stage 1  BM25 retrieval          31,000 →   2,000   (~3s)
Stage 2  Feature extraction       2,000 →   scored  (~9s)
Stage 3  Reranking + output         top →     100   (<1s)
```

### Why not embedding-based skill search?

Skills in this dataset are distributed uniformly — every skill appears ~12,000 times.
They carry near-zero IDF weight and cannot differentiate candidates.
The JD explicitly calls this out as a trap. Career description text is the gold signal.

### Stage 0 — Role Exclusion
Filters out obviously irrelevant roles (HR, Accounting, Sales, Graphic Design, etc.)
and candidates with <2.5 years of experience. Pure string matching on current title.

### Stage 1 — BM25 Retrieval
Builds a BM25Okapi index over concatenated career text (headline + summary + all job descriptions).
Queries with 30+ domain-specific IR/ranking/retrieval terms derived from the JD.
Retrieves top-2000 by BM25 score, normalised to [0,1].

### Stage 2 — Feature Extraction (40 features across 7 groups)

| Group | Features |
|-------|----------|
| IR Text Relevance | BM25 score, IR keyword density, production signal density, ranking/retrieval/eval mentions |
| Title/Role | Current title IR score, career best title, YOE fit (Gaussian at 6.5y) |
| Career Pattern | Product company fraction, career stability, consulting-only flag, research-only flag |
| Behavioral | Recency (exp decay), recruiter response, notice period, GitHub score, profile completeness |
| Location/Availability | City fit (Pune/Noida/Hyderabad/etc.), work mode fit, willing to relocate |
| Trust | Verification score (email + phone + LinkedIn) |
| Honeypot | Timeline inconsistency, expert skill with 0 duration, suspiciously perfect signals |

### Stage 3 — Weighted Scoring + Penalties

```python
score = weighted_sum(features, WEIGHTS) * penalty_multiplier
```

Multiplicative penalties for confirmed JD disqualifiers:
- Consulting-only career (TCS/Infosys/Wipro/Accenture/Capgemini/etc.): ×0.08
- Research-only (no production deployment): ×0.12
- LLM-only without prior IR (YOE<3.5 + LangChain dominant): ×0.40
- CV/Speech without NLP/IR: ×0.35
- Title inflation (rapid switching for title): ×0.60
- Honeypot detected: ×0.00 (never enters top-100)

---

## Key Design Decisions

**Behavioural signals as availability multipliers.** The JD says: "A perfect-on-paper candidate
who hasn't logged in for 6 months and has a 5% recruiter response rate is not actually available."
We apply exponential decay on recency (90-day half-life) and score notice period explicitly.

**Notice period matters.** JD says sub-30 days preferred; can buy out 30 days. 90+ days = lower bar.
We score: <30d=1.0, 30-60d=0.70, 60-90d=0.50, 90-120d=0.30, >120d=0.15.

**Consulting firm detection.** JD explicitly disqualifies candidates whose entire career is at
TCS/Infosys/Wipro/Accenture/Cognizant/Capgemini. We detect this and apply ×0.08 penalty.

**Latent IR experience detection.** A Swiggy Recommendation Engineer may never say "RAG" but
their career descriptions contain "ranking model", "A/B test", "offline-online correlation",
"collaborative filtering" — all high-signal IR vocabulary that our keyword density features capture.

---

## Output Format

```csv
candidate_id,rank,score,reasoning
CAND_0018499,1,1.0000,"Senior Machine Learning Engineer at Zomato (7 yrs exp); ..."
...
```

- Exactly 100 rows + 1 header row
- Ranks 1-100, each exactly once
- Scores monotonically non-increasing
- Reasoning: 1-2 sentences, evidence-based, candidate-specific

---

## File Structure

```
├── rank.py                      # Entry point
├── requirements.txt
├── config/
│   └── jd_config.py             # All constants: keywords, weights, firm lists
└── src/
    ├── pipeline.py              # Orchestrates Stage 0-3
    ├── stage0_filter.py         # Role exclusion
    ├── stage1_bm25.py           # BM25 index + retrieval
    ├── stage2_features.py       # Feature extraction coordinator
    ├── scoring.py               # Weighted score + penalty logic
    ├── reasoning.py             # Evidence-based reasoning generator
    └── features/
        ├── text_features.py     # IR/production keyword density
        ├── career_features.py   # Company type, stability, title scoring
        ├── behavioral_features.py  # Recency, response, notice, GitHub
        └── honeypot_detector.py # Timeline/skill inconsistency checks
```

---

## Compute Constraints

| Constraint | Limit | Actual |
|-----------|-------|--------|
| Runtime | ≤5 min | ~16s |
| Memory | ≤16 GB | <2 GB |
| Compute | CPU only | ✓ |
| Network | Off | ✓ (no API calls) |
| GPU | None | ✓ |

## Dependencies

- `rank-bm25==0.2.2` — BM25 implementation
- `numpy>=1.24` — array operations
- `python-dateutil>=2.8` — date parsing
