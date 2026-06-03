# MASTER LEARNING GUIDE — Intelligent Candidate Ranking System
## From Zero to Expert: Everything You Need to Build, Explain, and Defend This Project

---

## TABLE OF CONTENTS

- [Part 1 — Big Picture](#part-1--big-picture)
- [Part 2 — Complete Knowledge Map](#part-2--complete-knowledge-map)
- [Part 3 — Topic-by-Topic Learning Path](#part-3--topic-by-topic-learning-path)
- [Part 4 — Technology Stack](#part-4--technology-stack)
- [Part 5 — System Design](#part-5--system-design)
- [Part 6 — Building From Scratch — Roadmap](#part-6--building-from-scratch--roadmap)
- [Part 7 — Interview Preparation](#part-7--interview-preparation)
- [Part 8 — Project Implementation Mapping](#part-8--project-implementation-mapping)
- [Part 9 — Learning Order](#part-9--learning-order)

---

# PART 1 — BIG PICTURE

## What Problem Are We Solving?

### The Human Problem

Imagine you are a recruiter at a fast-growing startup. You have one open position: Senior AI Engineer. Within a week, 100,000 candidates have applied or are available on your platform. You have maybe two weeks to hire someone.

If you read one profile every 2 minutes, and you work 8 hours a day:
```
100,000 profiles × 2 minutes = 200,000 minutes = 3,333 hours = 416 working days
```

That is almost two years of reading, just to look at every profile once. This is the fundamental problem. **Humans cannot process information at this scale.** You need a machine to help you find the right people.

This is not a new problem. Libraries solved this with card catalogs. Google solved this for the web. LinkedIn, Indeed, Naukri solve this for jobs. Our project solves this for a specific job description against a pool of 100,000 candidates.

---

### Why Keyword Matching Fails

The most obvious solution: search for candidates who have "Machine Learning", "Python", "Ranking" in their profile. This is keyword matching. It fails in three important ways.

**Problem 1: False Positives**

A Marketing Manager who attended an "AI Workshop" and added "Machine Learning" to their skills section will match a search for "Machine Learning". They are completely wrong for a Senior AI Engineer role. Keyword matching cannot tell the difference.

**Problem 2: False Negatives**

A Swiggy engineer who spent 3 years building a recommendation system that "ranked discovery feed results using XGBoost, serving 50M daily users" might never have written the words "Machine Learning" explicitly — they called it a "ranking system". Keyword matching misses them.

**Problem 3: Cannot Rank**

If keyword matching finds 10,000 candidates who mention "Python", how do you order them? Who is #1 and who is #10,000? Keyword matching has no way to answer this. You need a ranking system.

**Real-world evidence:** In this project specifically, every skill appears exactly 12,000 times because they were randomly assigned. An HR Manager has the same skills distribution as a Search Engineer. A system that matches on skills will rank HR Managers at position 1, which is exactly what the sample submission demonstrates.

---

### Real-World Examples

**LinkedIn Recruiter:**
When a recruiter searches "Senior ML Engineer, India, 5+ years", LinkedIn doesn't just match keywords. It ranks candidates by: how closely their work experience matches, how recently they were active, whether they've responded to recruiters before, whether they're open to work, and dozens more signals. That is exactly what our project does.

**Google Search:**
When you search "best Indian restaurant near me", Google doesn't return every page that contains those words. It ranks by: how authoritative the website is (PageRank), how relevant the content is (BM25-like scoring), how close the restaurant is, how recent the reviews are. Our project is a search engine for candidates.

**Amazon Product Search:**
When you search "wireless headphones under 2000", Amazon ranks by: relevance to query, seller rating, number of reviews, Prime eligibility, price match. The product with the most keyword matches doesn't win — the best overall match wins. Our project does the same for candidates.

**YouTube Recommendations:**
YouTube doesn't just show you videos with keywords matching your search. It shows videos you're likely to watch based on your history, the video's engagement (likes, comments, watch time), and how recently it was uploaded. Our project considers candidate engagement (platform activity, response rates) similarly.

**Netflix Recommendations:**
Netflix predicts which movies you'll like based on what you and similar users have watched. Our project predicts which candidates a hiring manager will like based on how closely they match the job description — and whether they're actually available.

---

### How Our Project Fits

Our project is a **candidate search and ranking engine** that:
1. Takes a job description as the "query"
2. Treats 100,000 candidate profiles as the "document corpus"
3. Retrieves the most relevant candidates (like a search engine)
4. Ranks them by a multi-signal score (like a recommendation system)
5. Outputs the top 100 (like a search results page)

This is the same architecture used by LinkedIn Recruiter, GitHub Jobs, Indeed, and every other talent discovery platform — just simplified for a hackathon.

---

# PART 2 — COMPLETE KNOWLEDGE MAP

```
INTELLIGENT CANDIDATE RANKING
│
├── INFORMATION RETRIEVAL (IR)
│   ├── What is IR?
│   ├── Inverted Index
│   ├── TF-IDF
│   │   ├── Term Frequency (TF)
│   │   ├── Inverse Document Frequency (IDF)
│   │   └── TF-IDF Score
│   └── BM25
│       ├── Saturation (k1 parameter)
│       ├── Length Normalization (b parameter)
│       └── BM25Okapi variant
│
├── SEMANTIC SEARCH
│   ├── Natural Language Processing (NLP)
│   │   ├── Tokenization
│   │   ├── Stopword Removal
│   │   └── Vocabulary
│   ├── Word Embeddings
│   │   ├── Word2Vec
│   │   ├── GloVe
│   │   └── FastText
│   ├── Sentence Embeddings
│   │   ├── Sentence-BERT (SBERT)
│   │   ├── BGE Models
│   │   └── E5 Models
│   ├── Dense Retrieval
│   │   ├── Bi-encoder Architecture
│   │   └── Cross-encoder Architecture
│   ├── Vector Databases
│   │   ├── FAISS
│   │   ├── Pinecone
│   │   ├── Qdrant
│   │   └── Weaviate
│   └── Similarity Metrics
│       ├── Cosine Similarity
│       ├── Dot Product
│       └── Euclidean Distance
│
├── RANKING SYSTEMS
│   ├── Scoring Functions
│   │   ├── Linear / Weighted Scoring
│   │   ├── Additive Bonuses
│   │   └── Multiplicative Penalties
│   ├── Re-ranking
│   │   ├── Cross-encoder Re-ranking
│   │   └── Feature-based Re-ranking
│   └── Learning To Rank (LTR)
│       ├── Pointwise
│       ├── Pairwise (RankNet)
│       └── Listwise (LambdaMART)
│
├── RECOMMENDATION SYSTEMS
│   ├── Collaborative Filtering
│   │   ├── User-based CF
│   │   └── Item-based CF
│   ├── Content-based Filtering
│   ├── Matrix Factorization
│   ├── Two-Tower Models
│   └── Multi-stage Retrieval
│       ├── Candidate Generation
│       ├── Scoring
│       └── Re-ranking
│
├── FEATURE ENGINEERING
│   ├── Text Features
│   │   ├── Keyword Density
│   │   ├── TF-IDF Scores
│   │   └── Semantic Similarity
│   ├── Structural Features
│   │   ├── Years of Experience
│   │   └── Education Tier
│   ├── Behavioral Features
│   │   ├── Platform Activity
│   │   ├── Response Rate
│   │   └── GitHub Activity
│   └── Availability Features
│       ├── Notice Period
│       ├── Location Fit
│       └── Open-to-Work Flag
│
└── EVALUATION METRICS
    ├── Precision@K
    ├── Recall@K
    ├── Mean Average Precision (MAP)
    ├── Mean Reciprocal Rank (MRR)
    └── NDCG (Normalized Discounted Cumulative Gain)
        ├── DCG
        ├── IDCG
        └── Normalization
```

---

# PART 3 — TOPIC-BY-TOPIC LEARNING PATH

---

## TOPIC 1: Information Retrieval (IR)

### 1.1 What Is Information Retrieval?

Information Retrieval is the science of finding documents that satisfy an information need from a large collection.

When you type a question into Google, you have an **information need**. Google has billions of **documents** (web pages). Its job is to find and rank the pages that best satisfy your need. That is information retrieval.

In our project:
- The **information need** = the job description (find candidates who can do this job)
- The **document collection** = 100,000 candidate profiles
- The **task** = rank the most relevant candidates

IR is one of the oldest fields in computer science. Libraries were doing manual IR with card catalogs in the 1800s. The internet made automated IR essential.

---

### 1.2 The Inverted Index

**The problem:** You have 100,000 documents. For each search query, checking every document is too slow.

**The solution:** Build an index — like the index at the back of a textbook that tells you which pages mention "machine learning".

An **inverted index** is a data structure that maps each unique word to the list of documents that contain it.

```
Example:
Word "ranking"    → [doc_3, doc_7, doc_12, doc_99, ...]
Word "retrieval"  → [doc_3, doc_15, doc_42, ...]
Word "python"     → [doc_1, doc_2, doc_3, ...]
```

When you search for "ranking retrieval", you:
1. Look up "ranking" → list A
2. Look up "retrieval" → list B
3. Find documents in both (intersection) or score all of them

This takes milliseconds instead of scanning all documents. Google's entire web index works this way.

**In our project:** `BM25Okapi` in `stage1_bm25.py` builds an inverted index over all candidate career descriptions. The query "ranking retrieval recommendation search..." is looked up in this index to find the most relevant candidates.

---

### 1.3 TF-IDF

**TF-IDF = Term Frequency × Inverse Document Frequency**

Before BM25, TF-IDF was the standard way to score documents for a query. Understanding TF-IDF is essential to understanding BM25.

**Term Frequency (TF):**
How often does the query word appear in this document?

```
TF("ranking", document_A) = count of "ranking" in doc_A / total words in doc_A
```

If "ranking" appears 5 times in a 100-word document: TF = 5/100 = 0.05

**Inverse Document Frequency (IDF):**
How rare is this word across all documents? Rare words carry more information.

```
IDF("ranking") = log(total_documents / documents_containing_"ranking")
```

If 100 documents out of 100,000 mention "ranking":
IDF = log(100,000/100) = log(1000) = 3.0

If 50,000 documents mention "the":
IDF = log(100,000/50,000) = log(2) = 0.3

The word "the" is common (low IDF) — it tells you nothing about relevance.
The word "ranking" is rare (high IDF) — it strongly suggests IR expertise.

**TF-IDF Score:**
```
score = TF × IDF = 0.05 × 3.0 = 0.15
```

**Critical insight for our project:**
In this dataset, every skill appears ~12,000 times. So:
```
IDF("Python") = log(100,000/12,000) = log(8.33) = 2.12
IDF("ranking") = log(100,000/500) = log(200) = 5.3
```

"Ranking" in a career description is 2.5× more informative than "Python" in a skills list. This is why BM25 on career text automatically de-prioritizes skill keywords.

---

### 1.4 BM25 (Best Match 25)

BM25 is the modern upgrade to TF-IDF. It is used by Elasticsearch, Lucene, Solr, and most production search engines.

**The two problems TF-IDF has:**

**Problem 1 — No saturation:**
In TF-IDF, if "ranking" appears 100 times, the score is 100× higher than if it appears once. But a candidate who mentions "ranking" 100 times isn't 100× better than one who mentions it once. The relevance saturates.

**Problem 2 — No length normalization:**
A 2000-word career description will mention "ranking" more times than a 200-word one, just because it's longer. This doesn't mean the candidate is more qualified.

**BM25 fixes both:**

```
BM25(doc, term) = IDF(term) × [tf × (k1 + 1)] / [tf + k1 × (1 - b + b × doc_len/avg_doc_len)]
```

- `k1` (default 1.5): Saturation control. High k1 → more TF matters. Low k1 → quickly saturates.
- `b` (default 0.75): Length normalization. b=1 means full normalization; b=0 means no normalization.

**Visualizing saturation:**

```
tf = 1  → contribution ≈ 0.79  (with k1=1.5)
tf = 2  → contribution ≈ 1.14
tf = 5  → contribution ≈ 1.54
tf = 10 → contribution ≈ 1.73
tf = 50 → contribution ≈ 1.94
tf = ∞  → contribution → 2.0   ← saturates, never exceeds k1+1
```

Going from 1 mention to 2 is a big jump. Going from 10 to 11 barely matters. This matches intuition.

**In our project:**

`BM25Okapi` in `stage1_bm25.py` builds an index on career text for all 31,000 Stage 0 survivors. The query:
```
"ranking retrieval recommendation search embedding vector production deployed..."
```
is scored against every candidate's career text. Top 2,000 by BM25 score advance to Stage 2.

**Why this works despite skills being uniform noise:**
Skills that appear 12,000 times each have IDF ≈ 2.12. Domain terms like "NDCG" (appearing in ~50 docs) have IDF ≈ 7.6. BM25 automatically weights rare domain terms 3.6× more than common skills. We get semantic discrimination for free.

---

## TOPIC 2: Semantic Search & Embeddings

### 2.1 Why Keyword Matching Isn't Enough — Even Beyond Skills

BM25 finds candidates who use the exact same vocabulary as the query. But what if:
- A candidate says "discovery feed ranker" and the query says "recommendation system"?
- A candidate says "content-based scoring" and the query says "ranking algorithm"?

These are semantically identical but lexically different. BM25 scores them as unrelated. This is the gap that **semantic search** fills.

---

### 2.2 What Are Embeddings?

An embedding is a representation of text (or any data) as a list of numbers (a vector) such that similar meanings produce similar vectors.

**Simple analogy:**

Imagine plotting cities on a map. Two nearby cities (Delhi and Noida) are close on the map. Two distant cities (Delhi and Sydney) are far. The map coordinates are the "embedding" — a 2-number vector that captures geographic relationships.

Now imagine doing the same for words. "King" and "Queen" should be close. "King" and "Banana" should be far. Instead of 2 numbers, we use 768 numbers (dimensions) to capture the complex semantic relationships between words and sentences.

**How embeddings are learned:**

Neural networks are trained on billions of text pairs. The network learns: "these sentences mean the same thing → their vectors should be close." After training, the network can convert any new text into a vector that captures its meaning.

**Example:**

```
"I built a ranking system at Swiggy"
→ embedding → [0.2, 0.8, -0.3, 0.5, ..., 0.1]  ← 768 numbers

"Developed a recommendation engine for food delivery"
→ embedding → [0.19, 0.78, -0.28, 0.52, ..., 0.12]  ← very similar numbers

"Managed HR operations at TCS"
→ embedding → [-0.5, -0.2, 0.7, -0.3, ..., 0.9]  ← very different numbers
```

The first two are semantically close → their vectors are close. The third is unrelated → its vector is far.

---

### 2.3 Types of Embedding Models

**Word Embeddings (older):**
- Word2Vec (Google, 2013): Each word gets one vector. "bank" as financial institution and "bank" as river bank get the same vector.
- GloVe (Stanford, 2014): Similar idea, different training approach.
- FastText (Facebook, 2016): Handles misspellings and rare words by using character n-grams.

**Problem:** They don't handle context. "He sat by the bank" and "He deposited money at the bank" — "bank" gets the same embedding despite different meanings.

**Sentence/Contextual Embeddings (modern):**
- BERT (Google, 2018): Reads the entire sentence to embed each word. Context matters.
- Sentence-BERT / SBERT (2019): Fine-tuned BERT for computing sentence-level embeddings efficiently.
- BGE (BAAI, 2023): State-of-the-art open-source sentence embeddings. Used heavily in production IR.
- E5 (Microsoft, 2022): Another high-quality embedding model.

**The bi-encoder vs cross-encoder distinction (critical for understanding our system):**

**Bi-encoder:** Encode query and document separately → compare vectors.
```
embed(query) = [0.2, 0.8, ...]
embed(document) = [0.19, 0.78, ...]
similarity = cosine(embed(query), embed(document))
```
Fast — you can pre-compute all document embeddings offline. But less accurate because query and document never "see" each other during encoding.

**Cross-encoder:** Feed query AND document together into the model → get a relevance score.
```
score = model(query + "[SEP]" + document)  → 0.87
```
Very accurate — the model can compare them directly. But slow — must run the model for every (query, document) pair.

In production ranking systems: Bi-encoder for retrieval (fast, recall-focused), Cross-encoder for re-ranking the shortlist (slow but precise).

---

### 2.4 Cosine Similarity

Once you have two embedding vectors, how do you measure their similarity?

**Cosine similarity** measures the angle between two vectors. It ranges from -1 (opposite) to 1 (identical direction).

```
cosine(A, B) = (A · B) / (|A| × |B|)
             = dot_product(A, B) / (magnitude_A × magnitude_B)
```

**Why cosine and not Euclidean distance?**

Euclidean distance is affected by vector magnitude. A long description might have a larger vector magnitude simply because it has more words, even if it means the same thing as a shorter description. Cosine similarity normalizes for magnitude — it only measures direction (meaning), not size (length).

**Example:**
```
embed("recommendation system") = [1, 1, 0, 1]
embed("discovery feed ranker")  = [0.9, 1.1, 0.1, 0.8]
embed("HR payroll processing")  = [-1, -0.5, 1, -0.8]

cosine([1,1,0,1], [0.9,1.1,0.1,0.8]) = 0.94  ← very similar
cosine([1,1,0,1], [-1,-0.5,1,-0.8])  = -0.86  ← very different
```

---

### 2.5 Vector Databases

When you have 100,000 embeddings (each 768 numbers), finding the top-K most similar to a query embedding is called **Approximate Nearest Neighbor (ANN) search**.

Exact search would compare the query to all 100,000 vectors: O(n × d) = O(100,000 × 768) = 76.8M multiplications. For one query.

ANN algorithms find the approximate top-K much faster using special data structures.

**Key ANN algorithm: HNSW (Hierarchical Navigable Small World)**

Builds a multi-layer graph where nodes are connected to their nearest neighbors. Query traversal follows graph edges, skipping most of the space. Query time: O(log n) instead of O(n).

**Vector database tools:**
- **FAISS** (Facebook): Library, not a database. Runs in-memory. Very fast. Used in research and small-to-medium production.
- **Pinecone**: Managed cloud vector database. Pay per query. No infrastructure management.
- **Qdrant**: Open-source vector DB. Self-hosted. Production-ready with filtering.
- **Weaviate**: Open-source vector DB with built-in ML models.
- **Elasticsearch/OpenSearch**: Traditional search engines that added vector search support.

**Why we didn't use vector databases in this project:**
CPU-only constraint. Generating 31,000 embeddings on CPU: ~90 minutes. We had 5 minutes total. BM25 was the correct choice.

---

## TOPIC 3: Ranking Systems

### 3.1 What Is Ranking?

Ranking is the process of ordering a set of items by estimated relevance to a query. It is not just about finding relevant items — it is about ordering them correctly.

**Why order matters:**

If you have 100 relevant candidates but show the recruiter the weakest 10 first, you have failed. The recruiter doesn't have time to scroll to candidate #87.

NDCG@10 (our primary metric, worth 50% of the score) measures this directly — it cares deeply about whether the BEST candidates are at the TOP.

---

### 3.2 Scoring Functions

A scoring function maps a set of features to a single number. That number determines rank.

**Linear scoring (what we use):**
```
score = w1×f1 + w2×f2 + ... + wn×fn
```

Every feature is multiplied by a weight, all products are summed. Simple, interpretable, fast.

**Advantages:**
- Interpretable: you can explain every term
- Fast: one multiply+add per feature
- Monotone: higher feature values → higher score (if weights are positive)

**Disadvantages:**
- Cannot capture feature interactions: if a candidate is both at a product company AND has 7 years experience, the combination might be more valuable than the sum. Linear scoring misses this.
- Weights must be set manually (without training data)

**Non-linear scoring (XGBoost, neural networks):**
Can capture interactions like "high YOE AND product company = bonus" but requires labeled training data.

---

### 3.3 Multiplicative Penalties

Our scoring engine uses multiplicative penalties for confirmed disqualifiers:
```
if consulting_only: score × = 0.08
if research_only:   score × = 0.12
if honeypot:        score × = 0.00
```

**Why multiplicative and not additive?**

Additive penalty of -0.5: A great candidate with consulting history might score 0.85 - 0.5 = 0.35. They'd still appear at rank 50.

Multiplicative ×0.08: That same 0.85 becomes 0.85 × 0.08 = 0.068. They're effectively eliminated.

The JD says consulting-only is a **hard disqualifier**, not just a negative signal. Multiplicative penalties encode hard rules. Additive penalties encode soft preferences.

---

### 3.4 Re-ranking

Re-ranking is a two-phase approach:
1. **First-pass retrieval:** Fast, high recall — get the top 2,000 candidates
2. **Re-ranking:** Slow, high precision — carefully score the top 2,000 with richer features

This is used in every production ranking system:
- **Google:** BM25/ANN retrieval → BERT cross-encoder re-ranking
- **LinkedIn:** Quick candidate filter → ML model re-ranking
- **Our system:** BM25 retrieval → 40-feature weighted scoring

The key insight: spending 9 seconds on 2,000 candidates is feasible. Spending 9 seconds on 100,000 candidates would take 450 seconds — over budget.

---

## TOPIC 4: Learning To Rank (LTR)

### 4.1 What Is Learning To Rank?

Instead of manually designing a scoring formula (as we do), **Learning to Rank** trains a model to learn the optimal scoring function from labeled examples.

**What labeled data looks like:**
```
query: "Senior AI Engineer JD"
candidate A: [features...] → relevance: 3 (highly relevant)
candidate B: [features...] → relevance: 1 (somewhat relevant)
candidate C: [features...] → relevance: 0 (not relevant)
```

The model learns: "given these features, this candidate should score 3."

---

### 4.2 Three Approaches

**Pointwise LTR:**
Treat each (query, candidate) pair independently. Predict a relevance score. Train with mean squared error (regression) or cross-entropy (classification).

```
Model input:  [features of candidate]
Model output: relevance_score
Loss:         MSE(predicted_score, true_score)
```

Simple but ignores the ranking structure — it doesn't know that candidate A should be ranked above candidate B.

---

**Pairwise LTR:**
For each pair (A, B) where A is more relevant than B, train the model to score A higher than B.

```
Model input:  [features_A] - [features_B]
Model output: probability that A > B
Loss:         binary cross-entropy
```

**RankNet** (Microsoft, 2005) is the classic pairwise LTR algorithm. This approach directly optimizes "is A above B?" which is closer to what ranking actually means.

---

**Listwise LTR:**
Consider the entire ranked list together. Optimize a metric like NDCG directly.

```
Model input:  all candidates for a query
Model output: ranking scores
Loss:         directly related to NDCG
```

**LambdaMART** (Microsoft, 2010) is the gold standard listwise LTR. It uses gradient boosted trees (like XGBoost) to directly optimize NDCG. Used in production at Microsoft Bing, LinkedIn, and many others.

---

### 4.3 Why We Didn't Use LTR

LTR requires **labeled relevance data**:
```
(job_description, candidate, relevance_score) tuples
```

We have zero such labels. Without training data, we cannot train any of these models. We set weights manually from the JD analysis.

**What we WOULD do with labeled data:**
1. Start with our current 40 features
2. Get recruiters to label 500-1000 (JD, candidate, relevance) pairs
3. Train a LambdaMART model on those features and labels
4. LambdaMART would learn weights that directly optimize NDCG@10

This would likely outperform our hand-tuned weights significantly.

---

### 4.4 XGBoost Ranker and LightGBM Ranker

Both XGBoost and LightGBM implement gradient boosted decision trees and have built-in ranking modes.

**XGBoost with objective="rank:ndcg":**
Trains a gradient boosted tree ensemble to directly optimize NDCG. Each tree learns to correct the mistakes of previous trees. The final model is a sum of hundreds of trees.

**LightGBM with objective="lambdarank":**
Faster than XGBoost on large datasets. Uses histogram-based splits. Also directly optimizes NDCG.

**How they differ from linear scoring:**

Linear: `score = w1×f1 + w2×f2 + ...`

Gradient boosted: `score = tree1(features) + tree2(features) + ... + tree100(features)`

Each tree is a decision tree that captures non-linear combinations of features. "IF product_company_fraction > 0.9 AND yoe > 5 AND bm25 > 0.7 THEN bonus = 0.15" — this is the kind of rule a gradient boosted model learns automatically.

---

## TOPIC 5: Recommendation Systems

### 5.1 What Is a Recommendation System?

A recommendation system suggests items (products, movies, candidates) to users based on some model of preference. Our project is essentially a recommendation system: given a "user" (hiring manager) and their "preference" (job description), recommend the best "items" (candidates).

---

### 5.2 Collaborative Filtering

**Core idea:** "Users who liked similar things in the past will like similar things in the future."

**User-based CF:** Find users similar to you → recommend what they liked.
**Item-based CF:** Find items similar to what you liked → recommend those.

Netflix, Spotify, and Amazon use collaborative filtering heavily. Amazon's "customers also bought" is item-based CF.

**Limitation:** Requires historical interaction data. In our project, we don't have historical recruiter-candidate interactions.

---

### 5.3 Content-Based Filtering

**Core idea:** Recommend items that are similar to what you've liked, based on the item's content (features).

```
JD content: "ranking, retrieval, production ML, 6-8 years"
→ Find candidates whose profile content matches these features
```

Our project is primarily content-based filtering: match candidate content to JD content.

---

### 5.4 The Multi-Stage Recommendation Architecture

Every large-scale recommendation system (YouTube, Spotify, TikTok, LinkedIn) uses a multi-stage pipeline identical to ours:

```
Stage 1: Candidate Generation (Retrieval)
         100M+ items → 1,000 candidates
         Fast, high recall, rough match
         Technology: ANN, BM25

Stage 2: Scoring
         1,000 candidates → scored
         Medium speed, more features
         Technology: Feature extraction, linear models

Stage 3: Re-ranking
         scored → top K
         Slow, high precision, fine-grained
         Technology: Deep neural networks, cross-encoders

Stage 4: Post-processing
         Business rules, diversity, freshness
```

**YouTube's recommendation system (2016 paper by Covington et al.):**
Stage 1 uses a two-tower neural network: embed user history and embed video features separately, find nearest neighbors. Stage 2 uses a deep neural network with many features (video age, CTR, watch time, etc.).

**LinkedIn's talent recommendation:**
Stage 1 uses skill-matching and location filters. Stage 2 uses a gradient boosted model trained on recruiter clicks and messages. Stage 3 uses diversity constraints and recency boosts.

**Our project:**
Stage 0 (heuristic filter) + Stage 1 (BM25) + Stage 2 (40-feature extraction) + Stage 3 (weighted scoring) — identical architecture, simpler models.

---

## TOPIC 6: Feature Engineering

### 6.1 What Is Feature Engineering?

A model can only learn from numbers. Feature engineering is the process of converting raw data (text, dates, categories) into numbers that capture meaningful information for the model.

**Raw data:**
```json
{
  "current_title": "Senior ML Engineer",
  "years_of_experience": 7.2,
  "last_active_date": "2026-05-13",
  "notice_period_days": 15
}
```

**Features:**
```
current_title_ir_score = 0.82  (from TITLE_IR_SCORES lookup)
yoe_fit_score = 0.91           (from Gaussian(7.2, mu=6.5, sigma=2.5))
recency_score = 0.79           (from exp(-21/90))
notice_period_score = 1.00     (from step function, 15 days < 30)
```

Feature engineering converts domain knowledge into model inputs. The quality of features determines the quality of the model.

---

### 6.2 Types of Features in Our Project

**Text Features (from `text_features.py`):**

*IR Keyword Density*
```
ir_density = count(IR keywords in career text) / word_count × 100
```
Normalized to [0,1]. A candidate whose career descriptions are dense with IR vocabulary ("ranking", "retrieval", "BM25", "NDCG") gets a high score.

*Production Signal Density*
```
prod_density = count(production keywords) / word_count × 100
```
"Shipped", "deployed", "A/B tested", "50M users" — these words signal real production experience, not just academic study.

*Log-normalized Mention Counts*
```
lognorm(x) = log(1+x) / log(1+20)
```
Converts raw mention counts (0, 1, 2, ...) to [0,1] scale with diminishing returns. Going from 0 to 1 mention is significant. Going from 19 to 20 is negligible.

---

**Career Features (from `career_features.py`):**

*YOE Fit Score — Gaussian*
```python
import math
def yoe_fit(yoe):
    return math.exp(-0.5 * ((yoe - 6.5) / 2.5) ** 2)
```

This creates a bell curve centered at 6.5 years:
```
YOE  4.0 → score 0.70
YOE  5.0 → score 0.85
YOE  6.5 → score 1.00  ← peak
YOE  8.0 → score 0.85
YOE 10.0 → score 0.54
YOE 14.0 → score 0.13
```

Why Gaussian? The JD says "5-9 years is a range, not a requirement." A hard cutoff (exclude if yoe < 5) would miss a 4.5-year veteran who's perfect. Gaussian is a soft preference — it peaks at the sweet spot and decays gracefully.

*Product Company Fraction*
```python
product_months = sum(months at non-consulting companies)
total_months = sum(all months)
fraction = product_months / total_months
```

Weighted by duration. 5 years at Swiggy + 2 years at TCS = 5/7 = 0.71. Not just "has ever worked at a product company" but "what fraction of their career was product?"

*Title IR Score — Pattern Matching*
```python
TITLE_IR_SCORES = [
    ("recommendation systems engineer", 1.00),
    ("search engineer", 1.00),
    ("nlp engineer", 0.88),
    ("ml engineer", 0.78),
    ("data scientist", 0.55),
    ...
]
for pattern, score in TITLE_IR_SCORES:
    if pattern in title.lower():
        return score
return 0.05  # default
```

Ordered most-specific to least-specific. "Recommendation Systems Engineer" matches before "Engineer". First match wins.

---

**Behavioral Features (from `behavioral_features.py`):**

*Recency Score — Exponential Decay*
```python
import math
from datetime import date

def recency_score(last_active_date):
    days = (date.today() - last_active_date).days
    return math.exp(-days / 90.0)
```

```
Active today (0 days)   → score 1.000
Active 30 days ago      → score 0.716
Active 90 days ago      → score 0.368
Active 180 days ago     → score 0.135
Active 1 year ago       → score 0.018
```

The 90-day "half-life" was chosen because: 90 days = one business quarter. A recruiter at a startup expects responses within weeks. Someone inactive for a quarter is likely not seriously job-hunting.

*Notice Period Score — Step Function*
```python
def notice_period_score(days):
    if days <= 15:  return 1.00
    if days <= 30:  return 0.90
    if days <= 60:  return 0.70
    if days <= 90:  return 0.50
    if days <= 120: return 0.30
    return 0.15
```

Step function, not linear. The JD says "sub-30 preferred, can buy out 30 days." So the critical threshold is 30. 29 days and 30 days are nearly identical; 30 days and 90 days are dramatically different in what it means for the hiring process.

---

**Honeypot Detection Features (from `honeypot_detector.py`):**

These are binary flags that, when triggered, zero out the candidate's score entirely.

*Timeline Inconsistency*
```python
total_career_months = sum(job.duration_months for job in career_history)
max_possible = yoe * 12 + 18  # 18 months slack for overlaps
is_honeypot_timeline = total_career_months > max_possible
```

If someone claims 5 years of experience but their career history adds up to 10 years of job durations, something is wrong. The 18-month slack handles legitimate overlapping roles (e.g., a part-time consulting project during a full-time job).

*Impossible Skill Flag*
```python
for skill in skills:
    if skill.proficiency == "expert" and skill.duration_months == 0:
        return True  # honeypot
```

You cannot be an "expert" in something you've used for zero months. This is the primary synthetic honeypot signal mentioned in the submission spec.

---

### 6.3 Feature Normalization

Raw features have different scales:
- YOE: 0 to 20 (continuous)
- GitHub score: 0 to 100 (integer)
- Notice period: 0 to 180 days (integer)
- Open to work: True/False (boolean)

To combine these in a weighted sum, they must all be on the same scale [0,1].

**Methods used:**
- Min-max normalization: `(x - min) / (max - min)` — used for behavioral scores
- Gaussian normalization: `exp(-((x - mu) / sigma)^2 / 2)` — used for YOE
- Exponential decay: `exp(-x / scale)` — used for recency
- Step function: Lookup table — used for notice period
- Division by constant: `x / 100` — used for GitHub score, profile completeness

---

## TOPIC 7: Evaluation Metrics

### 7.1 Why Evaluation Metrics Matter

You need a way to measure: "Is my ranking good or bad?"

Without a metric, you're guessing. With a metric like NDCG, you can quantify improvement and compare different approaches.

In this hackathon, the evaluation metrics determine your score on the leaderboard. Understanding them tells you what to optimize.

---

### 7.2 Precision@K

**Question:** Of the top K candidates you returned, how many are actually relevant?

```
P@K = (number of relevant candidates in your top K) / K
```

**Example:**
Top 10 candidates: [relevant, relevant, not, relevant, not, relevant, not, not, relevant, not]
P@10 = 5 relevant / 10 total = 0.5

**In our hackathon:**
P@10 has 5% weight. Fraction of top 10 that are "tier 3+" relevant.

**Limitation:** Doesn't care about ORDER within the top K. Whether relevant candidates are at positions 1-5 or 6-10 doesn't matter for P@10. This is why P@10 is a weaker metric than NDCG@10.

---

### 7.3 Recall@K

**Question:** Of all relevant candidates in the dataset, what fraction did you find in your top K?

```
Recall@K = (relevant candidates in top K) / (total relevant candidates in dataset)
```

**Example:**
Dataset has 50 relevant candidates. You retrieved 8 of them in top 10.
Recall@10 = 8/50 = 0.16

**In our hackathon:** Not explicitly measured, but MAP is related.

---

### 7.4 MAP — Mean Average Precision

MAP measures average precision across all positions where a relevant candidate appears.

First understand **Average Precision (AP):**

```
AP = (1/R) × Σ[P@k × rel(k)]  for k = 1 to K
```

Where R = total relevant candidates, rel(k) = 1 if rank k is relevant, else 0.

**Example:**
Relevant positions: 1, 3, 5, 8 (4 relevant candidates total, R=4)
```
P@1 = 1/1 = 1.0  (rank 1 is relevant)
P@3 = 2/3 = 0.67 (ranks 1,3 are relevant)
P@5 = 3/5 = 0.6  (ranks 1,3,5 are relevant)
P@8 = 4/8 = 0.5  (ranks 1,3,5,8 are relevant)

AP = (1.0 + 0.67 + 0.6 + 0.5) / 4 = 0.69
```

MAP = mean of AP across multiple queries. Since we have one job description, MAP = AP.

**In our hackathon:** 15% weight. Rewards systems that consistently rank relevant candidates highly, not just the top few.

---

### 7.5 MRR — Mean Reciprocal Rank

**Question:** At what rank does your first relevant result appear?

```
MRR = 1 / rank_of_first_relevant_result
```

If the first relevant candidate is at rank 1: MRR = 1.0
If the first relevant candidate is at rank 5: MRR = 0.2
If the first relevant candidate is at rank 100: MRR = 0.01

**Not explicitly in our evaluation** but frequently asked in interviews.

---

### 7.6 NDCG — Normalized Discounted Cumulative Gain

**This is the most important metric in our evaluation (50% weight for NDCG@10).**

NDCG is sophisticated because it:
1. Considers the position of each relevant result (higher = better)
2. Handles graded relevance (a highly relevant result is worth more than a slightly relevant one)
3. Normalizes by the ideal ranking

**Step 1 — Discounted Cumulative Gain (DCG@K):**

```
DCG@K = Σ_{i=1}^{K}  rel_i / log2(i + 1)
```

`rel_i` = relevance score at rank i (could be 0, 1, 2, 3)
`log2(i+1)` = discount factor — results at lower positions contribute less

```
Rank 1: discount = 1/log2(2)  = 1/1.0 = 1.00  ← full contribution
Rank 2: discount = 1/log2(3)  = 1/1.58 = 0.63
Rank 3: discount = 1/log2(4)  = 1/2.0  = 0.50
Rank 5: discount = 1/log2(6)  = 1/2.58 = 0.39
Rank 10: discount = 1/log2(11) = 1/3.46 = 0.29
```

Getting a relevance-3 candidate at rank 1 is 3.46× more valuable than getting them at rank 10.

**Step 2 — Ideal DCG (IDCG@K):**

Calculate DCG if you had ranked all relevant candidates in perfect order (highest relevance first). This is the maximum possible DCG.

**Step 3 — NDCG@K:**

```
NDCG@K = DCG@K / IDCG@K
```

NDCG = 1.0: Your ranking is perfect. Every relevant candidate is in the right position.
NDCG = 0.0: None of your top K are relevant.
NDCG = 0.7: Your ranking is 70% as good as the theoretical perfect ranking.

**Why NDCG is the right metric for our use case:**

A recruiter reads candidates top-to-bottom and stops after the first few. If your best candidates are buried at positions 80-100, the recruiter will never see them. NDCG@10 captures this: it rewards systems that put the very best candidates at the very top.

**Why NDCG@10 at 50% weight:**

The hackathon designers care most about whether the top 10 candidates are excellent. A system that gets ranks 1-10 perfect but is mediocre at 11-100 still scores very well. Our system specifically focuses on NDCG@10 optimization by ensuring our top-scoring candidates are genuinely the best fit.

---

# PART 4 — TECHNOLOGY STACK

## 4.1 BM25 — rank-bm25 Library

**What it does:** Implements BM25Okapi for building inverted indexes and scoring documents against queries.

**Installation:** `pip install rank-bm25`

**Basic usage:**
```python
from rank_bm25 import BM25Okapi

corpus = [
    ["i", "built", "ranking", "system"],
    ["hr", "manager", "at", "tcs"],
    ["recommendation", "engine", "retrieval"],
]

bm25 = BM25Okapi(corpus)
scores = bm25.get_scores(["ranking", "retrieval"])
# → [0.82, 0.01, 0.65]  ← doc 0 and 2 score high, doc 1 (HR) scores low
```

**Pros:** Fast, no ML needed, excellent for domain vocabulary, works on CPU.
**Cons:** Cannot capture semantic similarity. "Ranker" and "ranking system" are treated as completely different.
**Alternatives:** TF-IDF (sklearn), Elasticsearch, OpenSearch.
**In our project:** Stage 1 retrieval.

---

## 4.2 Sentence Transformers

**What it does:** Python library for computing sentence embeddings using pre-trained transformer models.

**Installation:** `pip install sentence-transformers`

**Basic usage:**
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
sentences = ["ranking system", "recommendation engine", "hr manager"]
embeddings = model.encode(sentences)
# embeddings.shape → (3, 384)  ← 384-dimensional vectors
```

**Common models:**
- `all-MiniLM-L6-v2`: Fast, small (22MB), 384 dimensions. ~14ms per sentence on CPU.
- `all-mpnet-base-v2`: More accurate, larger (420MB), 768 dimensions. ~65ms per sentence on CPU.
- `BAAI/bge-large-en-v1.5`: State-of-the-art accuracy, 1.3GB, 1024 dimensions. Slow on CPU.
- `BAAI/bge-small-en-v1.5`: Accurate and small, 67MB, 384 dimensions. ~8ms per sentence on CPU.

**Pros:** Captures semantic similarity, state-of-the-art quality.
**Cons:** Slow on CPU (too slow for 31K candidates at 200ms each = 6200s).
**In our project:** NOT USED due to CPU constraint. Would be Stage 2 if we had a GPU.

---

## 4.3 FAISS — Facebook AI Similarity Search

**What it does:** Fast library for nearest neighbor search in high-dimensional vector spaces.

**Installation:** `pip install faiss-cpu`

**Basic usage:**
```python
import faiss
import numpy as np

# Build index
dimension = 384
index = faiss.IndexFlatIP(dimension)  # Inner product (= cosine for normalized vectors)
index.add(embeddings)  # add 100K embedding vectors

# Query
query_embedding = model.encode(["ranking system"])
distances, indices = index.search(query_embedding, k=100)  # top 100
```

**Index types:**
- `IndexFlatIP`: Exact search, no compression. Accurate but slow at scale.
- `IndexIVFFlat`: Approximate search using inverted file lists. Much faster.
- `IndexHNSWFlat`: HNSW-based. Fast and accurate, good for production.

**Pros:** Extremely fast even for millions of vectors. Works on CPU and GPU.
**Cons:** Requires pre-computed embeddings stored on disk. Memory-intensive.
**Alternatives:** FAISS is the standard. Alternatives: hnswlib (pure HNSW), ScaNN (Google).
**In our project:** NOT USED (same reason as sentence-transformers). Would replace BM25 Stage 1 with GPU.

---

## 4.4 Elasticsearch / OpenSearch

**What it does:** Distributed search engine built on Apache Lucene. Supports both BM25 (lexical) and vector search.

**Why relevant:** Production-grade, horizontally scalable. Used by Uber, Netflix, LinkedIn, and thousands of companies for search.

**BM25 query:**
```python
from elasticsearch import Elasticsearch
es = Elasticsearch()

result = es.search(index="candidates", body={
    "query": {
        "match": {
            "career_text": "ranking retrieval recommendation"
        }
    }
})
```

**Vector query (kNN):**
```python
result = es.search(index="candidates", body={
    "knn": {
        "field": "career_embedding",
        "query_vector": query_vector,
        "k": 100,
        "num_candidates": 1000
    }
})
```

**Hybrid BM25 + vector:**
```python
result = es.search(index="candidates", body={
    "query": {"match": {"career_text": "ranking"}},
    "knn": {"field": "embedding", "query_vector": qvec, "k": 100}
})
```

**Pros:** Production-ready, horizontally scalable, supports filtering, monitoring, and many query types.
**Cons:** Requires running a separate service. Not pure-Python. Complex to set up.
**In our project:** NOT USED (hackathon, no external services). Would be the production choice.

---

## 4.5 Pinecone, Qdrant, Weaviate — Vector Databases

All three are purpose-built vector databases that store embedding vectors and support fast ANN search with metadata filtering.

**Pinecone:**
- Managed cloud service (no infrastructure to manage)
- Simple API
- Pay per query
- Best for: teams that don't want to manage infrastructure

**Qdrant:**
- Open-source, self-hosted
- Supports filtering on metadata (e.g., "find top 100 similar AND country=India AND yoe>5")
- Great Rust-based performance
- Best for: production deployments with complex filtering needs

**Weaviate:**
- Open-source, self-hosted
- Has built-in ML models (can embed text internally)
- GraphQL API
- Best for: projects that want a database + embedding model in one

**In our project:** NOT USED (CPU constraint, no external services). Qdrant would be ideal for production.

---

## 4.6 NumPy

**What it does:** Fundamental library for numerical computation in Python. Arrays, linear algebra, statistics.

**Why essential:** Embeddings are NumPy arrays. BM25 scores are NumPy arrays. Any numerical operation at scale uses NumPy.

```python
import numpy as np

scores = np.array([0.9, 0.3, 0.7, 0.5])
top_indices = np.argsort(scores)[::-1]  # sorted indices, descending
# → [0, 2, 3, 1]  ← positions of 0.9, 0.7, 0.5, 0.3
```

**Pros:** Extremely fast (C-based implementation), vectorized operations, integrates with everything.
**Cons:** Single-machine, in-memory. For truly massive data, use distributed frameworks (Spark, Dask).
**In our project:** BM25 scores are returned as NumPy arrays. Score normalization uses NumPy operations.

---

## 4.7 Scikit-Learn

**What it does:** Machine learning library covering classification, regression, clustering, preprocessing.

**Relevant components:**
```python
from sklearn.feature_extraction.text import TfidfVectorizer  # TF-IDF
from sklearn.metrics.pairwise import cosine_similarity       # cosine distance
from sklearn.preprocessing import MinMaxScaler               # normalize features
```

**TF-IDF (alternative to BM25):**
```python
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)
query_vec = vectorizer.transform([query])
scores = cosine_similarity(query_vec, tfidf_matrix)
```

**In our project:** NOT USED directly. We use `rank-bm25` instead of sklearn TF-IDF because BM25 is better.

---

## 4.8 XGBoost and LightGBM

**XGBoost (eXtreme Gradient Boosting):**
- Gradient boosted decision tree ensemble
- `objective="rank:ndcg"` for learning to rank
- Used by winners of many Kaggle competitions

```python
import xgboost as xgb
model = xgb.XGBRanker(objective="rank:ndcg", n_estimators=100)
model.fit(X_train, y_train, group=group_sizes)
scores = model.predict(X_test)
```

**LightGBM:**
- Similar to XGBoost but 10-100× faster on large datasets
- `objective="lambdarank"` for learning to rank
- Histogram-based splitting (faster than XGBoost's exact splitting)

```python
import lightgbm as lgb
model = lgb.LGBMRanker(objective="lambdarank")
model.fit(X_train, y_train, group=group_sizes)
```

**In our project:** NOT USED (no training labels). Would replace weighted scoring if we had labeled data.

---

## 4.9 HuggingFace Transformers

**What it does:** Library for working with pre-trained transformer models (BERT, GPT, T5, etc.). The GitHub for AI models.

```python
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5")
model = AutoModel.from_pretrained("BAAI/bge-large-en-v1.5")

inputs = tokenizer("ranking system", return_tensors="pt")
outputs = model(**inputs)
embedding = outputs.last_hidden_state[:, 0, :]  # CLS token embedding
```

**In our project:** NOT USED directly. `sentence-transformers` wraps HuggingFace models more conveniently.

---

# PART 5 — SYSTEM DESIGN

## The Architecture Explained Stage by Stage

```
candidates.jsonl  ←── 465MB, 100,000 profiles
       │
       │  json.loads() per line → 100,000 Python dicts, ~2GB RAM
       ▼
┌──────────────────────────────────────────────────────────────┐
│ STAGE 0: ROLE EXCLUSION                                      │
│                                                              │
│  Purpose: Remove the 70% of candidates who are obviously    │
│           wrong (HR, Accounting, Sales, etc.) without any   │
│           ML — pure string matching.                        │
│                                                              │
│  Input:  100,000 candidates                                  │
│  Output: ~31,000 candidates                                  │
│  Time:   0.1 seconds                                         │
│                                                              │
│  Technology: Python string.lower().contains()               │
│                                                              │
│  Key code (stage0_filter.py):                               │
│    if any(term in title.lower() for term in EXCLUDED):      │
│        continue  # skip this candidate                       │
│    if yoe < 2.5 or yoe > 20:                                │
│        continue                                              │
└──────────────────────────────────────────────────────────────┘
       │
       │  31,000 candidates
       ▼
┌──────────────────────────────────────────────────────────────┐
│ STAGE 1: BM25 RETRIEVAL                                     │
│                                                              │
│  Purpose: Find the top-2000 candidates whose career text    │
│           best matches the JD's IR vocabulary.              │
│                                                              │
│  Input:  31,000 candidates                                   │
│  Output: 2,000 (candidate, bm25_score) pairs                │
│  Time:   ~3 seconds                                          │
│                                                              │
│  Technology: rank-bm25 (BM25Okapi)                         │
│                                                              │
│  Process:                                                    │
│  1. For each candidate, concatenate all career text         │
│  2. Tokenize (lowercase, regex split, remove stopwords)     │
│  3. Build inverted index over all 31,000 documents          │
│  4. Query: "ranking retrieval recommendation search..."     │
│  5. Score each candidate via BM25 formula                   │
│  6. Keep top-2000 by score                                   │
│  7. Normalize scores to [0,1]                               │
└──────────────────────────────────────────────────────────────┘
       │
       │  2,000 (candidate, bm25_score) pairs
       ▼
┌──────────────────────────────────────────────────────────────┐
│ STAGE 2: FEATURE EXTRACTION                                  │
│                                                              │
│  Purpose: For each of 2,000 candidates, compute 40          │
│           features that capture all dimensions of fit:      │
│           text relevance, career quality, availability,      │
│           and data integrity.                                │
│                                                              │
│  Input:  2,000 candidates + bm25_score                      │
│  Output: 2,000 feature dictionaries (40 floats each)        │
│  Time:   ~9 seconds                                          │
│                                                              │
│  Technology: Pure Python (re, math, datetime)               │
│                                                              │
│  Feature groups:                                             │
│  A. Text features      (text_features.py):                  │
│     - ir_keyword_density, production_signal_density,        │
│       ranking/retrieval/eval mentions, penalty flags        │
│  B. Career features    (career_features.py):                │
│     - title_ir_score, yoe_fit, product_company_fraction,    │
│       stability, consulting/research/inflation flags        │
│  C. Behavioral features (behavioral_features.py):           │
│     - recency, notice_period, github, response_rate,        │
│       city_fit, verification, completeness                  │
│  D. Honeypot features  (honeypot_detector.py):              │
│     - timeline_inconsistency, impossible_skill,             │
│       suspiciously_perfect, education_anomaly               │
└──────────────────────────────────────────────────────────────┘
       │
       │  2,000 feature dictionaries
       ▼
┌──────────────────────────────────────────────────────────────┐
│ STAGE 3: SCORING + RERANKING                                │
│                                                              │
│  Purpose: Compute final score, apply penalties, sort,       │
│           take top 100, generate reasoning.                 │
│                                                              │
│  Input:  2,000 feature dicts                                │
│  Output: 100 ranked candidates with scores and reasoning    │
│  Time:   <1 second                                           │
│                                                              │
│  Process:                                                    │
│  1. if is_honeypot: score = 0.0  (hard zero)                │
│  2. base = Σ(weight_i × feature_i)  (19 features)          │
│  3. if open_to_work: base += 0.04 × base                   │
│  4. Apply multiplicative penalties                          │
│  5. final = base × penalty_multiplier                       │
│  6. Sort by (-score, candidate_id)                          │
│  7. Take top 100                                             │
│  8. Normalize: score / max_score                            │
│  9. Generate 1-2 sentence evidence-based reasoning          │
└──────────────────────────────────────────────────────────────┘
       │
       │  100 result rows
       ▼
submission.csv
(candidate_id, rank, score, reasoning)
```

---

# PART 6 — BUILDING FROM SCRATCH — ROADMAP

## Week 1: Python and Data Fundamentals

**Goal:** Be comfortable processing large JSON datasets and doing text manipulation.

**Topics:**
- Python: lists, dicts, file I/O, functions, classes, list comprehensions
- JSON / JSONL format: `json.loads()`, `json.dumps()`
- String manipulation: `.lower()`, `re.findall()`, `.split()`
- Basic math: `math.log`, `math.exp`, Gaussian formula

**Practice tasks:**
1. Read a JSONL file and count unique values for a field
2. Build a keyword frequency counter over a corpus
3. Filter a list of dicts by multiple conditions
4. Compute average, median, standard deviation without libraries

**Mini project:** Read `candidates.jsonl`. Print the distribution of `current_title` values. Find all candidates with "engineer" in their title who have YOE > 5.

---

## Week 2: Information Retrieval and BM25

**Goal:** Understand and implement BM25 from scratch. Understand inverted indexes.

**Topics:**
- Tokenization and stopword removal
- Inverted index data structure
- TF, IDF, TF-IDF formulas
- BM25 formula: saturation, length normalization
- `rank-bm25` library API

**Practice tasks:**
1. Build an inverted index manually in Python (dict of word → list of doc_ids)
2. Implement TF-IDF from scratch (without sklearn)
3. Use `rank-bm25` to search a corpus of job descriptions for "machine learning"

**Mini project:** Build a simple candidate search engine using BM25. Input: search query. Output: top-10 matching candidates by career text.

---

## Week 3: Feature Engineering

**Goal:** Convert raw candidate data into meaningful numerical features.

**Topics:**
- Normalization techniques: min-max, Gaussian, log1p, exponential decay
- Designing step functions for categorical ranges
- Keyword density calculation
- Pattern matching with regular expressions

**Practice tasks:**
1. Implement `yoe_fit_score` using the Gaussian formula
2. Implement `recency_score` using exponential decay
3. Implement `ir_keyword_density`: count keyword hits per 100 words
4. Build a feature extractor that returns a dict of 10 features for any candidate

**Mini project:** For each of 100 random candidates, compute 10 features. Print a table. Look at the top and bottom candidates — do the features make intuitive sense?

---

## Week 4: Scoring and Ranking

**Goal:** Combine features into a final score. Understand weighted linear scoring.

**Topics:**
- Weighted linear combination: `score = Σ(w_i × f_i)`
- Additive bonuses vs. multiplicative penalties
- Sorting by score: `sorted(candidates, key=lambda c: -c['score'])`
- Precision@K and NDCG as evaluation concepts

**Practice tasks:**
1. Implement `compute_score()` using a weights dictionary
2. Test: change one weight and observe how rankings shift
3. Implement honeypot detection (5 checks)
4. Implement multiplicative penalties and verify they dominate

**Mini project:** Run the full pipeline (Stage 0→3) on a sample of 1,000 candidates. Print the top 20. Inspect each one manually — does it make sense?

---

## Week 5: Evaluation Metrics

**Goal:** Implement NDCG, MAP, P@K. Understand what they measure.

**Topics:**
- Precision@K formula
- DCG formula with log2 discount
- NDCG = DCG / IDCG normalization
- MAP formula

**Practice tasks:**
1. Implement `precision_at_k(retrieved, relevant, k)`
2. Implement `dcg_at_k(ranking, relevance_scores, k)`
3. Implement `ndcg_at_k(ranking, relevance_scores, k)`
4. Create test cases: perfect ranking (NDCG=1.0), worst ranking (NDCG≈0)

**Mini project:** Given a ground truth ranking and your system's ranking, compute NDCG@10, NDCG@50, MAP, P@10. Understand what improving each metric requires.

---

## Week 6: Embeddings and Semantic Search

**Goal:** Understand how embeddings work. Run sentence-transformers. Understand why we didn't use them.

**Topics:**
- What are vectors and high-dimensional spaces?
- Cosine similarity formula and implementation
- sentence-transformers: `SentenceTransformer.encode()`
- FAISS: building an index, querying for top-K

**Practice tasks:**
1. Embed 10 job titles and visualize which ones are close using cosine similarity
2. Compare BM25 results vs embedding similarity results for the same query
3. Measure time: how long does it take to embed 1000 candidates on your CPU?
4. Calculate: how long would it take to embed 31,000 candidates? 100,000?

**Mini project:** Build a small semantic search system for 100 candidates. Compare its top-10 to BM25's top-10. Where do they agree? Where do they differ? Why?

---

## Week 7: End-to-End System Assembly

**Goal:** Assemble all components into a working pipeline. Run it on the full dataset.

**Topics:**
- Modular Python design: separating stages into files
- Command-line argument parsing with `argparse`
- CSV writing with the `csv` module
- Self-validation: checking your own output for spec compliance

**Practice tasks:**
1. Refactor your code from weeks 2-5 into separate modules
2. Build a `rank.py` entry point with `--candidates` and `--out` arguments
3. Add a `validate_submission()` function that checks all submission rules
4. Run on the full 100,000 candidates and measure runtime

**Mini project:** Produce your first submission.csv. Inspect the top 10 manually. Are they genuine ML/AI/Search engineers? Are there any obvious mistakes?

---

## Week 8: Optimization and Analysis

**Goal:** Improve the system. Understand tradeoffs. Prepare to defend decisions.

**Topics:**
- Ablation testing: remove one feature at a time and observe ranking changes
- Weight tuning: systematically adjust weights and compare top-10
- Consulting firm analysis: verify the penalty is working
- Honeypot analysis: verify none in top 100

**Practice tasks:**
1. Run the system with `ir_keyword_density` weight = 0 (removed). Does top-10 change?
2. Run with consulting penalty = 0. Do consulting-only candidates appear in top-100?
3. Add a new feature (e.g., `education_tier_score`). Does it improve the top-10?
4. Read the SYSTEM_EXPLAINER.md and prepare answers to judge questions

**Mini project:** Write a 2-minute explanation of your system. Record yourself explaining it. Watch it back. Can you explain every decision clearly?

---

# PART 7 — INTERVIEW PREPARATION

## Topic: BM25

**Beginner:**
- Q: What is BM25 used for? A: Scoring documents by relevance to a text query.
- Q: What does IDF stand for? A: Inverse Document Frequency — measures how rare a term is.
- Q: Why is IDF important? A: Rare terms are more informative. "The" tells you nothing; "NDCG" tells you a lot.

**Intermediate:**
- Q: How does BM25 improve on TF-IDF? A: Adds saturation (tf doesn't grow unboundedly) and length normalization (long docs aren't automatically better).
- Q: What is the k1 parameter in BM25? A: Controls saturation. k1=1.5 means tf=10 is barely better than tf=5. Higher k1 → more credit for repeated terms.
- Q: What is the b parameter? A: Length normalization factor. b=1 → full normalization; b=0 → no normalization.

**Advanced:**
- Q: Why does BM25 naturally de-prioritize skills that appear in 12,000 out of 100,000 documents? A: Because IDF(skill) = log(100000/12000) ≈ 2.1. A skill word appearing 3 times contributes 3 × 2.1 = 6.3. A domain term appearing in 50 docs: IDF ≈ 7.6, so one occurrence contributes 7.6. The domain term is more discriminative per occurrence.
- Q: When would you choose Elasticsearch over rank-bm25? A: When you need to update the index incrementally (new candidates joining platform), when you need distributed search across shards, or when you need complex queries combining BM25 with filters and aggregations.

---

## Topic: Embeddings and Semantic Search

**Beginner:**
- Q: What is an embedding? A: A fixed-size list of numbers (vector) that represents text such that similar texts have similar vectors.
- Q: What is cosine similarity? A: A measure of the angle between two vectors. 1 = identical direction (very similar), 0 = perpendicular (unrelated), -1 = opposite.
- Q: Why can't we use word2vec for sentences? A: Word2Vec gives one vector per word regardless of context. "I went to the bank" (river) and "I deposited money at the bank" (financial) would give the same vector for "bank".

**Intermediate:**
- Q: What is the difference between bi-encoder and cross-encoder? A: Bi-encoder embeds query and document separately then compares. Cross-encoder reads both together and outputs a relevance score. Bi-encoder is faster but less accurate; cross-encoder is slower but more accurate.
- Q: Why is HNSW faster than exact nearest-neighbor search? A: HNSW builds a multi-layer graph of approximate nearest neighbors. Query traversal follows graph edges, visiting O(log n) nodes instead of all n nodes.
- Q: What is the curse of dimensionality? A: In high-dimensional spaces (e.g., 768 dimensions), distances between points become nearly equal — everything is "far" from everything else. ANN algorithms like HNSW partially mitigate this.

**Advanced:**
- Q: How would you handle embedding drift in a production ranking system? A: Monitor the distribution of similarity scores over time. If scores between known-relevant pairs decrease, retrain or update the embedding model. Maintain a labeled test set and run offline evaluation on every model update.
- Q: When would you prefer BM25 over embeddings for a production ranking system? A: When the query vocabulary is exact domain terms (legal, medical, technical); when latency requirements are tight (<10ms); when compute budget is CPU-only; when interpretability is required.

---

## Topic: NDCG and Ranking Metrics

**Beginner:**
- Q: What does NDCG@10 measure? A: How good your top-10 ranking is, compared to the perfect ranking.
- Q: Why does rank 1 matter more than rank 10 in NDCG? A: The DCG formula uses a log2 discount: rank 1 contributes fully, rank 10 contributes only 29%.
- Q: What is the difference between P@10 and NDCG@10? A: P@10 is binary (relevant or not) and doesn't care about order within top-10. NDCG@10 considers both relevance grades and position.

**Intermediate:**
- Q: If NDCG@10 = 0.8 and NDCG@50 = 0.7, what does this tell you? A: Your system is better at finding the very best candidates (top 10) than at consistently surfacing relevant candidates throughout the top 50. The drop from 0.8 to 0.7 suggests your ranking quality decreases for positions 11-50.
- Q: What is IDCG? A: Ideal DCG — the DCG you would achieve if you ranked all relevant candidates in perfect order (highest relevance first). Used to normalize DCG to [0,1].
- Q: Why is NDCG preferred over MAP for graded relevance? A: MAP assumes binary relevance (relevant/not relevant). NDCG handles graded relevance (highly relevant = 3, somewhat relevant = 1, not relevant = 0), which is more realistic.

**Advanced:**
- Q: How would you directly optimize NDCG during model training? A: NDCG is not differentiable (it involves sorting, which is not continuous). LambdaMART approximates the gradient of NDCG using lambda functions that weight pairwise swaps by their impact on NDCG. The model then gradient-descends on these approximate gradients.
- Q: What is the offline-online gap in ranking evaluation? A: Offline metrics (NDCG computed on static labeled data) don't always correlate with online metrics (actual recruiter engagement in A/B tests). A model can improve offline NDCG but worsen recruiter click rates if it optimizes for textual relevance but ignores factors like response rate or recency.

---

## System Design Questions

**Q: Design a candidate ranking system for LinkedIn Recruiter that handles 200 million candidates and 100,000 active job descriptions.**

Answer structure:
1. **Scale requirements:** 200M candidates × 100K JDs = 20T pairs. Cannot score all pairs. Multi-stage is mandatory.
2. **Offline pre-computation:** Embed all 200M candidates (GPU farm, batch processing). Store in distributed vector DB (Qdrant cluster or FAISS shards).
3. **Stage 1 (retrieval):** For each JD query, ANN search retrieves top 1,000 candidates in <50ms. Uses pre-computed embeddings.
4. **Stage 2 (scoring):** Feature extraction on 1,000 candidates: behavioral signals (from Redis), profile freshness, location fit. Gradient boosted model (LightGBM trained on recruiter engagement data) scores each.
5. **Stage 3 (re-ranking):** Cross-encoder on top 100 for final fine-grained ranking. <200ms total latency.
6. **Freshness:** Candidate profile updates trigger re-embedding. New candidates immediately enter the ANN index.
7. **Monitoring:** Log NDCG@10 from recruiter click data. A/B test model updates.

---

**Q: How would you handle a cold-start problem in candidate ranking?**

Cold start = a new candidate or new job description with no historical data.

For new candidates: Use profile content only (no behavioral signals). Behavioral features default to neutral (recency = assume recently joined, response rate = 0.5). Profile completeness acts as a proxy for engagement.

For new JDs: Content-based matching using the JD text directly (BM25 or embeddings). No collaborative filtering possible. Gradually incorporate recruiter feedback once the JD receives views/clicks.

Long-term solution: Synthetic behavioral signals based on similar profiles. Train a model that predicts behavioral signals from profile content.

---

# PART 8 — PROJECT IMPLEMENTATION MAPPING

| Concept | Where Used | Importance | File |
|---------|-----------|-----------|------|
| **BM25** | Stage 1 retrieval: 31K→2K | Very High | `stage1_bm25.py` |
| **Inverted Index** | Inside BM25Okapi | High | `stage1_bm25.py` |
| **TF-IDF** | Foundation for BM25 | Medium (conceptual) | (background) |
| **Tokenization** | Building BM25 corpus | High | `stage1_bm25.py` |
| **Stopword Removal** | BM25 tokenization | Medium | `stage1_bm25.py` |
| **IDF** | Why skills are noise | Very High (insight) | `jd_config.py` |
| **Keyword Density** | IR feature extraction | Very High | `text_features.py` |
| **Log Normalization** | Count feature scaling | High | `text_features.py` |
| **Gaussian Distribution** | YOE fit scoring | High | `career_features.py` |
| **Exponential Decay** | Recency scoring | High | `behavioral_features.py` |
| **Pattern Matching** | Title IR scoring | Very High | `career_features.py` |
| **Weighted Linear Scoring** | Final score formula | Very High | `scoring.py` |
| **Multiplicative Penalties** | Disqualifier encoding | Very High | `scoring.py` |
| **NDCG@10** | Primary evaluation metric | Very High | (evaluation, not code) |
| **P@K** | Secondary evaluation metric | Medium | (evaluation) |
| **MAP** | Secondary evaluation metric | Medium | (evaluation) |
| **Learning To Rank** | NOT USED (no labels) | High (conceptual) | (background) |
| **Embeddings** | NOT USED (CPU constraint) | High (conceptual) | (background) |
| **Vector Search** | NOT USED (CPU constraint) | High (conceptual) | (background) |
| **Collaborative Filtering** | NOT USED (no user data) | Medium (conceptual) | (background) |
| **Honeypot Detection** | Data integrity | High | `honeypot_detector.py` |
| **Multi-stage Pipeline** | Overall architecture | Very High | `pipeline.py` |
| **Evidence-based Reasoning** | Stage 4 compliance | High | `reasoning.py` |
| **Monotone Scores** | Submission spec | High | `pipeline.py` |
| **Consulting Firm Detection** | Career quality | Very High | `career_features.py` |
| **Production Signal Density** | Experience validation | Very High | `text_features.py` |
| **Behavioral Signals** | Availability encoding | High | `behavioral_features.py` |
| **Notice Period Scoring** | Hiring feasibility | High | `behavioral_features.py` |
| **City Fit Scoring** | Location matching | Medium | `behavioral_features.py` |
| **GitHub Score** | External validation | Medium | `behavioral_features.py` |

---

# PART 9 — LEARNING ORDER

## Must Learn First (Week 1-2)

These are the foundations. Nothing else makes sense without them.

1. **Python fundamentals** — lists, dicts, file I/O, functions, modules
2. **JSON / JSONL** — how the data is stored, how to read it
3. **Text processing** — tokenization, lowercasing, regex basics
4. **Inverted Index** — how search engines find documents efficiently
5. **TF-IDF** — the formula behind search scoring, understand IDF deeply
6. **BM25** — the upgrade to TF-IDF used in every production search engine

---

## Learn Next (Week 3-5)

These concepts directly appear in the feature engineering and scoring.

7. **Feature Engineering** — how to convert raw data to numbers
8. **Normalization techniques** — min-max, Gaussian, log1p, exponential decay
9. **Weighted linear scoring** — the simplest ranking model
10. **Multiplicative vs additive** — why penalties are multiplicative
11. **NDCG** — the primary evaluation metric, understand the formula deeply
12. **P@K and MAP** — secondary metrics, understand what they measure differently

---

## Learn Later (Week 6-7)

Important for understanding the bigger picture and future improvements.

13. **Embeddings** — what they are, how they're generated, what they capture
14. **Cosine similarity** — how to compare embedding vectors
15. **Sentence transformers** — `all-MiniLM-L6-v2`, BGE models
16. **Dense retrieval** — bi-encoder vs cross-encoder
17. **FAISS** — how to store and search embedding vectors
18. **Recommendation systems** — collaborative filtering, content-based, multi-stage pipelines

---

## Optional Advanced Topics (After Week 8)

These are for deepening expertise and preparing for senior engineer interviews.

19. **Learning to Rank** — pointwise, pairwise, listwise (LambdaMART)
20. **XGBoost and LightGBM** — gradient boosted trees for ranking
21. **Elasticsearch** — distributed production search infrastructure
22. **HNSW / ANN algorithms** — how vector databases achieve fast nearest-neighbor search
23. **Transformer architecture** — self-attention, BERT internals
24. **A/B testing for ranking** — how to evaluate ranking changes in production
25. **Offline-online correlation** — why your offline NDCG metric may not match online recruiter engagement
26. **Matrix factorization** — the math behind collaborative filtering
27. **Two-tower neural models** — deep learning for retrieval at YouTube/Google scale

---

## Quick Reference: Concept Importance

```
CRITICAL (understand completely):
  BM25 | NDCG | Weighted Scoring | Feature Engineering
  Inverted Index | IDF | Multiplicative Penalties | Pipeline Architecture

HIGH (understand well):
  TF-IDF | Embeddings | Cosine Similarity | Exponential Decay
  Gaussian Distribution | Consulting Firm Detection | Honeypot Detection
  P@K | MAP | Product Company Detection

MEDIUM (understand the idea):
  Dense Retrieval | FAISS | Sentence Transformers | LambdaMART
  Collaborative Filtering | Cross-encoder | A/B Testing

NICE TO KNOW (for advanced discussions):
  HNSW | Transformer Architecture | Two-Tower Models
  Matrix Factorization | Offline-Online Gap | XGBoost Internals
```

---

## One-Page Summary

```
You are solving: Find the top 100 candidates from 100,000 for a Senior AI Engineer JD.

The trap: Skills are uniform noise. Skill matching → HR Managers ranked first.

The insight: Signal is in career description text. BM25 on text → IR engineers ranked first.

The architecture:
  Stage 0 → Exclude obviously wrong roles (0.1s)
  Stage 1 → BM25 retrieval on career text (3s)
  Stage 2 → Extract 40 features (9s)
  Stage 3 → Weighted score + penalties → top 100 (0.4s)

The key features:
  bm25_score (0.13)          ← overall text match
  ir_keyword_density (0.10)  ← how IR-vocabulary-dense is their career?
  current_title_ir_score (0.12) ← are they a Search/Rec/NLP Engineer?
  product_company_fraction (0.08) ← are they from product, not consulting?
  recency_score (0.04)       ← are they active and hirable?

The key penalties:
  is_consulting_only → × 0.08   ← TCS/Infosys all-career → eliminated
  is_honeypot        → × 0.00   ← impossible profile → eliminated

The evaluation:
  NDCG@10 (50%) ← get ranks 1-10 exactly right
  NDCG@50 (30%) ← get ranks 1-50 right
  MAP (15%)     ← surface all relevant candidates
  P@10 (5%)     ← at least 7/10 in top 10 are relevant

The result:
  100 candidates, all ML/AI/NLP/Search/Recommendation engineers
  0 honeypots, 0 HR managers, 0 accountants
  16 seconds runtime on CPU, no GPU, no API calls
```

---

*This document is self-contained. Master everything in Part 9's "Must Learn First" and "Learn Next" sections and you will be capable of building this project independently, explaining every design decision, and answering any judge or interview question about it.*
