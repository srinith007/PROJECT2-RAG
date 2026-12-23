"""Measure evidence retrieval using labeled rows. No generation calls."""
import argparse
from contextlib import nullcontext
import csv
import time
from pathlib import Path

from rag import ROOT, Pinecone, extract, load_dotenv, prepare, retrieve

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dense", "sparse", "unfiltered", "hybrid"], default="hybrid")
    parser.add_argument("document", type=Path)
    parser.add_argument("cases", type=Path, help="CSV with question and evidence columns")
    args = parser.parse_args()
    mode = args.mode
    filename = {"sparse": "sparse.csv", "dense": "dense-baseline.csv", "unfiltered": "hybrid-unfiltered.csv",
                "hybrid": "hybrid.csv"}[mode]
    load_dotenv(ROOT / ".env")
    records = extract(args.document.name, args.document.read_bytes())
    with args.cases.open(encoding="utf-8-sig") as f:
        cases = list(csv.DictReader(f))
    if not cases:
        parser.error("Supply at least one test question.")
    for case in cases:
        if not case.get("question") or not case.get("evidence") or not any(
                case["evidence"] in r["text"] for r in records):
            parser.error("Each case needs a question and an exact excerpt from one passage.")
    rows = []
    with (nullcontext() if mode == "sparse" else Pinecone()) as pc:
        index, namespace = prepare(pc, records) if pc is not None else (None, None)
        for case in cases:
            question, line = case["question"], case["evidence"]
            start = time.perf_counter()
            hits = retrieve(index, namespace, question, records, mode)
            ms = round((time.perf_counter() - start) * 1000)
            rank = next((i for i, hit in enumerate(hits, 1) if line in hit["text"]), 0)
            rows.append((question, line, rank, ms))
    with (ROOT / filename).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "expected_excerpt", "rank_0_if_missing", "retrieval_ms"])
        writer.writerows(rows)
    ranks = [r[2] for r in rows]
    print(f"Hit@1 {ranks.count(1)}/{len(rows)}, Hit@3 {sum(map(bool,ranks))}/{len(rows)}, "
          f"MRR@3 {sum(1/r for r in ranks if r)/len(rows):.3f}")


if __name__ == "__main__":
    main()
