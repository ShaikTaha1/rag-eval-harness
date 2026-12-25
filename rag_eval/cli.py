"""CLI for offline RAG retrieval benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .metrics import run_benchmark, write_eval_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-eval", description="Benchmark lexical RAG retrieval strategies.")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("benchmark", help="Evaluate overlap_tf, bm25, and bm25_title_boost.")
    cmd.add_argument("--corpus", type=Path, required=True)
    cmd.add_argument("--qa", type=Path, required=True)
    cmd.add_argument("--k", type=int, default=3)
    cmd.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)

    summary = run_benchmark(args.corpus, args.qa, k=args.k)
    json_path, md_path = write_eval_report(summary, args.out)
    print(json.dumps({"best_strategy": summary["results"][0]["strategy"], "ndcg_at_k": summary["results"][0]["ndcg_at_k"], "markdown": str(md_path), "json": str(json_path)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
