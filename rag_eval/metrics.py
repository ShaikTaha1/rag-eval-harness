"""Pure-Python lexical retrievers and IR ranking metrics (Precision@K, Recall@K, MRR, NDCG@K, faithfulness)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset({"the", "a", "an", "is", "are", "of", "to", "in", "for", "and", "or", "on", "with", "how", "what"})


def tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


def _bm25_scores(query_tokens: list[str], docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    n_docs = len(docs_tokens)
    avgdl = sum(len(d) for d in docs_tokens) / max(1, n_docs)
    df: Counter[str] = Counter()
    for d in docs_tokens:
        for tok in set(d):
            df[tok] += 1

    scores: list[float] = []
    for d in docs_tokens:
        dl = len(d)
        tf = Counter(d)
        score = 0.0
        for term in query_tokens:
            if tf[term] == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + k1 * (1.0 - b + b * (dl / max(1e-9, avgdl)))
            score += idf * ((tf[term] * (k1 + 1.0)) / denom)
        scores.append(score)
    return scores


def retrieve(corpus: list[dict[str, str]], query: str, strategy: str, k: int) -> list[dict[str, str]]:
    q_toks = tokenize(query)
    if strategy == "overlap_tf":
        q_set = set(q_toks)
        ranked = sorted(
            corpus,
            key=lambda doc: (-sum(1 for t in tokenize(doc["text"]) if t in q_set), doc["id"]),
        )
        return ranked[:k]

    if strategy == "bm25":
        docs_toks = [tokenize(d["text"]) for d in corpus]
        scores = _bm25_scores(q_toks, docs_toks)
    elif strategy == "bm25_title_boost":
        docs_toks = [tokenize((d["title"] + " ") * 2 + d["text"]) for d in corpus]
        scores = _bm25_scores(q_toks, docs_toks)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    paired = sorted(zip(scores, corpus), key=lambda item: (-item[0], item[1]["id"]))
    return [doc for _s, doc in paired[:k]]


def faithfulness_overlap(answer: str, contexts: list[str]) -> float:
    ans_toks = set(tokenize(answer))
    if not ans_toks:
        return 0.0
    ctx_toks = set(tokenize(" ".join(contexts)))
    return len(ans_toks & ctx_toks) / len(ans_toks)


def evaluate_strategy(corpus: list[dict[str, str]], qa_set: list[dict[str, Any]], strategy: str, k: int = 3) -> dict[str, Any]:
    precisions, recalls, mrrs, ndcgs, faith = [], [], [], [], []
    for item in qa_set:
        relevant = set(item["relevant_ids"])
        top_docs = retrieve(corpus, item["query"], strategy, k)
        top_ids = [d["id"] for d in top_docs]

        hits = [1 if doc_id in relevant else 0 for doc_id in top_ids]
        precisions.append(sum(hits) / max(1, k))
        recalls.append(sum(hits) / max(1, len(relevant)))

        rr = 0.0
        for rank, h in enumerate(hits, start=1):
            if h:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

        dcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(hits, start=1))
        ideal_hits = [1] * min(len(relevant), k)
        idcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(ideal_hits, start=1))
        ndcgs.append((dcg / idcg) if idcg > 0 else 0.0)

        if "reference_answer" in item:
            faith.append(faithfulness_overlap(item["reference_answer"], [d["text"] for d in top_docs]))

    def _avg(xs: list[float]) -> float:
        return round(sum(xs) / max(1, len(xs)), 4)

    return {
        "strategy": strategy,
        "k": k,
        "precision_at_k": _avg(precisions),
        "recall_at_k": _avg(recalls),
        "mrr": _avg(mrrs),
        "ndcg_at_k": _avg(ndcgs),
        "faithfulness_overlap": _avg(faith),
    }


def run_benchmark(corpus_path: Path, qa_path: Path, k: int = 3) -> dict[str, Any]:
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    qa_set = json.loads(qa_path.read_text(encoding="utf-8"))
    results = [evaluate_strategy(corpus, qa_set, strat, k=k) for strat in ("overlap_tf", "bm25", "bm25_title_boost")]
    results.sort(key=lambda r: (-r["ndcg_at_k"], -r["mrr"]))
    return {"k": k, "queries": len(qa_set), "corpus_docs": len(corpus), "results": results}


def write_eval_report(summary: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_report.json"
    md_path = out_dir / "eval_report.md"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# RAG Retrieval Benchmark (k={summary['k']})",
        "",
        f"- **Corpus docs:** `{summary['corpus_docs']}` · **Queries:** `{summary['queries']}`",
        "",
        "| Strategy | Precision@K | Recall@K | MRR | NDCG@K | Faithfulness |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in summary["results"]:
        lines.append(
            f"| `{r['strategy']}` | `{r['precision_at_k']:.4f}` | `{r['recall_at_k']:.4f}` | `{r['mrr']:.4f}` | `{r['ndcg_at_k']:.4f}` | `{r['faithfulness_overlap']:.4f}` |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
