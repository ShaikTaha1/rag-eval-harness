"""Edge-case tests for RAG evaluation metrics."""

from __future__ import annotations

import unittest

from rag_eval.metrics import evaluate_strategy, faithfulness_overlap, retrieve


class TestRagEdgeCases(unittest.TestCase):
    def test_empty_answer_faithfulness_is_zero(self) -> None:
        self.assertEqual(faithfulness_overlap("", ["some context"]), 0.0)

    def test_unknown_strategy_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            retrieve([{"id": "1", "title": "t", "text": "x"}], "q", "nonexistent", 1)

    def test_no_relevant_hits_scores_zero_mrr_and_ndcg(self) -> None:
        corpus = [{"id": "d1", "title": "Apples", "text": "Orchards harvest apples in autumn."}]
        qa = [{"query": "snowflake warehouse credits", "relevant_ids": ["missing"]}]
        res = evaluate_strategy(corpus, qa, "bm25", k=1)
        self.assertEqual(res["mrr"], 0.0)
        self.assertEqual(res["ndcg_at_k"], 0.0)


if __name__ == "__main__":
    unittest.main()
