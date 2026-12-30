"""Measure HTTP retrieval on the fixed CVM company index. Uses the standard library."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean
from urllib.parse import urlencode
from urllib.request import urlopen

from retrieval.embedding_model import ESPERADO
from retrieval.metrics import MODES, recall_at_k, reciprocal_rank

FIXTURES = Path(__file__).resolve().parents[1] / "benchmarks" / "cvm"
CORPUS = FIXTURES / "companies.csv"
QUESTIONS = FIXTURES / "questions.json"


def get(path, **params):
    url = f"http://127.0.0.1:8000/{path}"
    if params:
        url += "?" + urlencode(params)
    with urlopen(url, timeout=60) as response:
        return json.load(response)


def load_cases():
    with CORPUS.open(encoding="utf-8", newline="") as stream:
        companies = {
            re.sub(r"\D", "", row["CNPJ_CIA"])
            for row in csv.DictReader(stream, delimiter=";")
        }
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    texts = {case["question"].strip().casefold() for case in questions}
    if len(texts) < 30 or len(texts) != len(questions) or "" in texts:
        raise ValueError("Need at least 30 distinct, nonempty questions")
    for case in questions:
        expected = set(case["relevant"])
        if not expected or not expected <= companies:
            raise ValueError(f"Missing CVM label for {case['question']}")
    return companies, questions


def check_index(companies):
    health = get("health")
    embeddings = health["embeddings"]
    if not embeddings["loaded"] or embeddings["model"] != ESPERADO:
        raise ValueError(f"Unexpected embedding model: {embeddings}")
    if not health["database"]["pgvector"]:
        raise ValueError("pgvector is unavailable")
    stats = get("stats")
    if stats["by_source"] != {"cvm": len(companies)}:
        raise ValueError(f"Unexpected source counts: {stats['by_source']}")
    indexed = set()
    for offset in range(0, len(companies), 200):
        page = get("companies", source="cvm", offset=offset, limit=200)
        indexed.update(row["cnpj"] for row in page)
    if indexed != companies:
        raise ValueError("Indexed CNPJs differ from the fixed CVM snapshot")
    return health, stats


def measure(companies, questions):
    details = []
    means = {}
    for mode in MODES:
        results = []
        for case in questions:
            # The hybrid candidate pool changes with limit. Keep both real rankings.
            ranked = {}
            for limit in (5, 50):
                rows = get("search", q=case["question"], mode=mode, limit=limit)
                if not isinstance(rows, list) or len(rows) > limit:
                    raise ValueError(f"Invalid /search response for {case['question']}")
                ids = [row["cnpj"] for row in rows]
                if len(set(ids)) != len(ids) or not set(ids) <= companies:
                    raise ValueError(f"Unexpected /search CNPJs for {case['question']}")
                ranked[limit] = ids
            expected = case["relevant"]
            results.append({
                **case,
                "mode": mode,
                "ranked_at_5": ranked[5],
                "ranked_at_50": ranked[50],
                "recall_at_5": recall_at_k(expected, ranked[5], 5),
                "mrr_at_5": reciprocal_rank(expected, ranked[5]),
                "mrr_at_50": reciprocal_rank(expected, ranked[50]),
            })
        means[mode] = {
            key: mean(result[key] for result in results)
            for key in ("recall_at_5", "mrr_at_5", "mrr_at_50")
        }
        details.extend(results)
    return means, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="Commit used to build the API")
    parser.add_argument("--output", required=True, type=Path, help="Report directory")
    args = parser.parse_args()
    companies, questions = load_cases()
    health, stats = check_index(companies)
    means, details = measure(companies, questions)
    model = health["embeddings"]["model"]
    report = {
        "commit": args.commit,
        "corpus_sha256": hashlib.sha256(CORPUS.read_bytes()).hexdigest(),
        "questions_sha256": hashlib.sha256(QUESTIONS.read_bytes()).hexdigest(),
        "question_count": len(questions),
        "embeddings": health["embeddings"],
        "database": health["database"],
        "index": stats,
        "means": means,
        "results": details,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = [
        "## CVM company search",
        "",
        f"{len(questions)} questions · {len(companies)} companies · `{model}`",
        f"Commit `{args.commit}`",
        "",
        "| Mode | Recall@5 | MRR@5 | MRR@50 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for mode, scores in means.items():
        summary.append(
            f"| {mode} | {scores['recall_at_5']:.4f} | "
            f"{scores['mrr_at_5']:.4f} | {scores['mrr_at_50']:.4f} |"
        )
    (args.output / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
