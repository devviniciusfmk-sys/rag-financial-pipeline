"""Compara vetor, trigrama e hibrido no gabarito sintetico.

Nao consulta o PostgreSQL e nao carrega modelo de embeddings.
"""

from __future__ import annotations

import json
from pathlib import Path

from retrieval.metrics import compare_gabarito

ROOT = Path(__file__).resolve().parents[1]
GABARITO = ROOT / "eval" / "gabarito.json"


def main() -> None:
    gabarito = json.loads(GABARITO.read_text(encoding="utf-8"))
    report = compare_gabarito(gabarito)
    k = report["k"]
    print(f"gabarito: {report['kind']}  perguntas: {report['questions']}  k: {k}")
    print(f"{'modo':<10} {'recall@' + str(k):>10} {'MRR':>8}")
    for mode in ("vector", "trigram", "hybrid"):
        means = report["means"][mode]
        print(f"{mode:<10} {means['recall_at_k']:10.4f} {means['mrr']:8.4f}")


if __name__ == "__main__":
    main()
