# ADR-001: Offline Lexical IR Baselines for RAG Evaluation

- **Status:** Accepted
- **Owner:** Taha Shaik
- **Scope:** `rag-eval-harness`

## Context

Teams often deploy embedding or reranking upgrades without a reproducible baseline. A zero-dependency lexical benchmark (`overlap_tf`, `bm25`, `bm25_title_boost`) establishes deterministic lower-bound retrieval quality (`Precision@K`, `Recall@K`, `MRR`, `NDCG@K`) and checks answer-context faithfulness overlap in CI before introducing external vector databases or GPU models.

## Trade-Offs & Next Steps

- Pure-Python BM25 runs reproducibly in milliseconds with zero network calls or embedding drift.
- Lexical scoring misses pure synonyms/paraphrases; treat these scores as **regression guardrails** and add dense/hybrid RRF evaluation when plugging in live embeddings.
