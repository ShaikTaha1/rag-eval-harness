# RAG Evaluation Harness

[![CI](https://github.com/ShaikTaha1/rag-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/ShaikTaha1/rag-eval-harness/actions)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

Zero-dependency offline **RAG retrieval evaluation harness**. Benchmarks chunking and lexical ranking strategies (`overlap_tf` vs `bm25` vs `bm25_title_boost`) over labeled QA datasets, computing **Precision@K, Recall@K, MRR, NDCG@K, and answer faithfulness token-overlap**—plus a Markdown comparison table.

## Benchmark Pipeline

<p align="center">
  <img src="./assets/rag-pipeline.svg" alt="RAG Evaluation Harness Pipeline" width="100%" />
</p>

```mermaid
flowchart LR
    A["Corpus Docs + QA Gold Labels"] --> B["Chunker\n(fixed / section-aware)"]
    B --> C["Retrievers\n(TF-Overlap, BM25, Title-Boost BM25)"]
    C --> D["Metrics\n(Recall@K, Precision@K, MRR, NDCG@K)"]
    D --> E["Comparison Report\n(eval_report.md + .json)"]
```

## Architecture Decision & Edge-Case Tests

- **ADR:** [`docs/ADR-001-lexical-rag-baselines.md`](docs/ADR-001-lexical-rag-baselines.md) — deterministic lexical IR baselines and upgrade path to hybrid/dense retrieval.
- **Edge-Case Tests:** [`tests/test_edge_cases.py`](tests/test_edge_cases.py) — empty faithfulness, unknown strategy validation, and zero-hit MRR/NDCG (**4/4 tests passing**).
- **Governance:** [`SECURITY.md`](SECURITY.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)

## Quick Start

```bash
python3 -m rag_eval.cli benchmark --corpus sample_data/corpus.json --qa sample_data/qa.json --k 3 --out artifacts
python3 -m unittest discover -s tests -v
```
