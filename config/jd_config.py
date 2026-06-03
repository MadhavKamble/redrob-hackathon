"""
Job description constants, keyword lists, scoring weights, and penalty configuration.
All data derived from the actual JD; nothing arbitrary.
"""

# ── Consulting firms explicitly named as disqualifiers in the JD ──────────────
CONSULTING_FIRMS = {
    "tcs", "tata consultancy services",
    "infosys",
    "wipro",
    "accenture",
    "cognizant", "cognizant technology solutions",
    "capgemini",
    "hcl", "hcl technologies",
    "tech mahindra",
    "mphasis",
    "hexaware",
    "mindtree",
    "lti", "larsen & toubro infotech", "ltimindtree",
    "niit technologies",
    "cyient",
    "mastech",
    "igate",
    "patni",
    "zensar",
    "persistent systems",   # service-heavy, borderline — softer flag
}

# ── IR/Ranking/Retrieval/Recommendation keywords (domain vocabulary) ──────────
# Captures latent IR experience even without "RAG"/"LangChain" buzzwords.
IR_KEYWORDS = [
    "ranking", "ranker", "ranked", "rerank", "re-rank",
    "retrieval", "retrieve", "retrieved",
    "recommendation", "recommender", "recommended",
    "search", "searcher",
    "relevance", "relevant",
    "matching", "matcher",
    "similarity", "similar",
    "embedding", "embeddings",
    "bm25", "tf-idf", "tfidf",
    "vector", "vectors",
    "dense retrieval", "sparse retrieval",
    "hybrid search", "hybrid retrieval",
    "faiss", "elasticsearch", "opensearch", "solr",
    "pinecone", "weaviate", "qdrant", "milvus", "chroma",
    "learning-to-rank", "ltr",
    "lambdamart", "lambda mart",
    "collaborative filtering",
    "matrix factorization",
    "information retrieval",
    "inverted index",
    "discovery feed", "discovery system",
    "candidate matching", "job matching",
    "semantic search", "semantic similarity",
    "bi-encoder", "cross-encoder",
    "recall", "precision at",
    "ann", "approximate nearest neighbor",
    "hnsw",
    "item-to-item", "user-to-item",
    "two-tower", "dual encoder",
    "query understanding",
    "index", "indexing",
    "document ranking", "passage ranking",
]

# ── Production/deployment signals ─────────────────────────────────────────────
PRODUCTION_KEYWORDS = [
    "shipped", "ship",
    "deployed", "deploy", "deployment",
    "production", "prod",
    "at scale", "million", "millions", "billion",
    "real users", "real traffic",
    "a/b test", "a/b testing", "ab test",
    "online",
    "latency", "throughput", "qps",
    "serving", "inference",
    "live system", "live traffic",
    "rollout",
    "launched", "launch",
    "end-to-end",
    "owned", "ownership",
]

# ── Evaluation framework keywords ─────────────────────────────────────────────
EVAL_KEYWORDS = [
    "ndcg", "normalized discounted cumulative gain",
    "map", "mean average precision",
    "mrr", "mean reciprocal rank",
    "precision@", "recall@", "hit rate",
    "offline-online", "offline online correlation",
    "a/b test", "a/b framework",
    "evaluation framework",
    "benchmark",
    "ground truth",
    "annotation",
    "relevance judgment",
]

# ── Embedding / vector architecture keywords ──────────────────────────────────
EMBEDDING_KEYWORDS = [
    "sentence-transformer", "sentence transformer",
    "bge", "e5", "gte",
    "openai embedding", "ada-002", "text-embedding",
    "bi-encoder", "cross-encoder",
    "embedding model", "embedding space",
    "dense vector", "sparse vector",
    "cosine similarity", "dot product similarity",
    "contrastive learning", "triplet loss",
    "dpr", "dense passage retrieval",
]

# ── Learning-to-rank model keywords ───────────────────────────────────────────
LTR_KEYWORDS = [
    "xgboost ranker", "xgboost rank",
    "lightgbm ranker", "lgbm ranker",
    "lambdamart", "lambda mart",
    "pointwise", "pairwise", "listwise",
    "learning to rank", "learning-to-rank",
    "ranknet", "rankboost",
    "gradient boosted rank",
    "ranking model", "ranking loss",
]

# ── Vector DB / search infra keywords ─────────────────────────────────────────
VECTOR_DB_KEYWORDS = [
    "elasticsearch", "opensearch", "solr",
    "faiss", "pinecone", "weaviate", "qdrant", "milvus", "chroma",
    "redis search", "pgvector", "vespa",
    "vector database", "vector store", "vector index",
    "knn", "k-nn", "ann search",
]

# ── Research-only red flags ────────────────────────────────────────────────────
RESEARCH_KEYWORDS = [
    "published", "publication",
    "paper", "papers",
    "arxiv",
    "journal",
    "conference proceedings", "icml", "neurips", "iclr", "acl", "emnlp",
    "lab", "laboratory",
    "academic",
    "thesis", "dissertation",
    "postdoc", "post-doc",
    "research scientist",   # without "applied" prefix
    "intern",               # research intern = weaker signal
]

# ── LLM-only buzzwords (flag when YOE < 3 and no prior IR) ───────────────────
LLM_ONLY_KEYWORDS = [
    "langchain",
    "openai api", "chatgpt api",
    "gpt-4", "gpt-3", "gpt4", "gpt3",
    "langsmith",
    "prompt engineering",
    "rag pipeline", "rag system",   # acceptable if paired with pre-LLM retrieval
    "llm wrapper",
    "chain of thought",
    "agent framework",
]

# ── CV / Speech domain (disqualified if no NLP/IR) ────────────────────────────
CV_SPEECH_KEYWORDS = [
    "computer vision", "object detection", "image segmentation",
    "yolo", "resnet", "cnn", "convolutional",
    "ocr",
    "speech recognition", "asr", "tts", "speech synthesis",
    "wav2vec", "whisper",
    "robotics", "ros",
]

# ── Title → IR relevance score mapping ────────────────────────────────────────
# Patterns matched via substring (lowercased). First match wins (ordered by specificity).
TITLE_IR_SCORES = [
    ("recommendation systems engineer", 1.00),
    ("recommendation engineer",         1.00),
    ("search engineer",                 1.00),
    ("ranking engineer",                1.00),
    ("retrieval engineer",              1.00),
    ("applied ml engineer",             0.92),
    ("applied machine learning",        0.92),
    ("nlp engineer",                    0.88),
    ("senior nlp engineer",             0.90),
    ("staff machine learning",          0.90),
    ("staff ml",                        0.90),
    ("lead ai engineer",                0.88),
    ("senior ai engineer",              0.87),
    ("ai engineer",                     0.82),
    ("machine learning engineer",       0.80),
    ("ml engineer",                     0.78),
    ("senior machine learning",         0.82),
    ("senior ml",                       0.82),
    ("senior data scientist",           0.65),
    ("data scientist",                  0.55),
    ("senior software engineer (ml)",   0.52),
    ("software engineer (ml)",          0.48),
    ("ai research engineer",            0.45),  # "research" is a mild downgrade
    ("junior ml engineer",              0.28),
    ("junior machine learning",         0.28),
    ("data engineer",                   0.22),
    ("software engineer",               0.18),
    ("full stack",                      0.10),
    ("frontend",                        0.05),
    ("backend",                         0.12),
    ("devops",                          0.10),
    ("cloud engineer",                  0.10),
    ("qa engineer",                     0.05),
]

# ── Cities preferred by JD ────────────────────────────────────────────────────
PREFERRED_CITIES = {
    "pune", "noida", "hyderabad", "mumbai",
    "delhi", "gurugram", "gurgaon", "new delhi",
    "bengaluru", "bangalore", "chennai",
}

# ── BM25 query for Stage 1 retrieval ─────────────────────────────────────────
BM25_QUERY_TERMS = (
    "ranking retrieval recommendation search embedding vector production deployed "
    "similarity matching relevance evaluation ndcg map mrr bm25 elasticsearch "
    "faiss learning-to-rank collaborative filtering hybrid dense sparse "
    "information retrieval candidate matching semantic search "
    "shipped owned a/b testing offline-online "
    "python nlp machine learning applied"
).split()

# ── Stage 0 exclusion: title substrings that disqualify immediately ───────────
EXCLUDED_TITLE_TERMS = [
    "hr manager", "human resources", "hr executive", "hr specialist", "hr generalist",
    "recruiter", "talent acquisition",
    "accountant", "accounting", "finance manager", "ca ",
    "sales executive", "sales manager", "business development",
    "content writer", "copywriter", "technical writer",
    "graphic designer", "ui designer", "ux designer", "visual designer",
    "marketing manager", "digital marketing", "seo specialist",
    "customer support", "customer success", "support engineer",
    "civil engineer", "mechanical engineer", "structural engineer",
    "electrical engineer",
    "supply chain", "logistics",
    "operations manager",   # not ML ops
    "tally", "six sigma",
    "interior design",
    "teacher", "professor", "lecturer",
    "nurse", "doctor", "pharmacist",
    "financial analyst",  # not data analyst
    "legal", "lawyer", "attorney",
    "project manager",   # broad exclusion; might re-include via BM25 if description is strong
]

# ── Scoring weights (must sum to ≤1.0; remainder absorbed by normalization) ───
WEIGHTS = {
    "bm25_score":               0.13,
    "ir_keyword_density":       0.10,
    "production_signal_density":0.08,
    "ranking_mentions_norm":    0.03,
    "retrieval_mentions_norm":  0.03,
    "eval_framework_norm":      0.02,
    "current_title_ir_score":   0.12,
    "career_best_title_score":  0.05,
    "yoe_fit_score":            0.03,
    "product_company_fraction": 0.08,
    "career_stability_score":   0.04,
    "research_ratio_inverted":  0.08,
    "recency_score":            0.04,
    "recruiter_response_score": 0.03,
    "notice_period_score":      0.03,
    "github_score":             0.03,
    "city_fit_score":           0.02,
    "profile_completeness":     0.02,
    "verification_score":       0.02,
}

# ── Multiplicative penalties (applied after weighted base score) ──────────────
PENALTIES = {
    "is_consulting_only":   0.08,
    "is_research_only":     0.12,
    "llm_only_no_ir":       0.40,
    "cv_speech_no_nlp":     0.35,
    "title_inflation":      0.60,
    "honeypot":             0.00,  # forced to 0; never enters top-100
}
