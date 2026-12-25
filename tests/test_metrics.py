import unittest
from pathlib import Path

from rag_eval.metrics import run_benchmark

DATA = Path(__file__).resolve().parent.parent / "sample_data"


class TestRagEval(unittest.TestCase):
    def test_benchmark_metrics_in_range(self) -> None:
        summary = run_benchmark(DATA / "corpus.json", DATA / "qa.json", k=2)
        self.assertEqual(len(summary["results"]), 3)
        best = summary["results"][0]
        self.assertGreaterEqual(best["recall_at_k"], 0.75)
        self.assertGreaterEqual(best["mrr"], 0.75)
        self.assertGreaterEqual(best["ndcg_at_k"], 0.75)
        self.assertGreater(best["faithfulness_overlap"], 0.5)


if __name__ == "__main__":
    unittest.main()
