"""Balanced answer evaluation for the ten fictional samples. Uses live OpenRouter."""
import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path

import rag

QA = rag.ROOT / "examples" / "qa"


def grade(case, chunks, answer):
    if not case["evidence"]:
        return ("pass" if answer == rag.UNKNOWN else "fail", "n/a", "n/a")
    values = case["evidence"].split("|")
    found = True
    cited = True
    for i, value in enumerate(values, 1):
        prefix = f"Doc {i} · " if len(values) > 1 else ""
        supporting = [c for c in chunks if c["source"].startswith(prefix) and value in c["text"]]
        found &= bool(supporting)
        cited &= any(f"[{c['source']}]" in answer for c in supporting)
    def pattern(v):
        return r"(?<![\d.])" + re.escape(v.removesuffix(".00")) + r"(?:\.00)?(?!\d|\.\d)"
    correct = all(re.search(pattern(value), answer) for value in values)
    return ("pass" if correct and found and cited else "fail", found, cited)


def main():
    rag.load_dotenv(rag.ROOT / ".env")
    with (QA / "questions.csv").open() as f:
        cases = list(csv.DictReader(f))
    files = rag.library()
    samples = {}
    for name, digest in json.loads((QA / "samples.json").read_text()).items():
        if name not in files:
            raise SystemExit(f"Missing benchmark file: {name}. See README.md for the ten-file setup or use the saved results in examples/.")
        data = files[name].read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Sample changed: {name}. No questions sent.")
        samples[name] = rag.extract(name, data)
    rows = []
    for case in cases:
        docs = {n: samples[n] for n in case["files"].split("|")}
        start = time.monotonic()
        hits = rag.retrieve_selected(None, docs, case["question"], "sparse", {})
        try:
            result = rag.answer(case["question"], hits)
            status, found, cited = grade(case, hits, result)
        except Exception as exc:
            status, found, cited, result = "error", "", "", type(exc).__name__
        rows.append(dict(**case, mode="sparse", model=os.getenv("OPENROUTER_MODEL") or rag.MODEL,
                         hits=len(hits), answer=result, expected_evidence_found=found,
                         supporting_citations=cited, result=status, seconds=round(time.monotonic()-start,2)))
        print(case["id"], status, result, flush=True)
    with (QA / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if any(r["result"] != "pass" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
