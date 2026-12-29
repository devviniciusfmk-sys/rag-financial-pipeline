"""Medidas de busca e a nota combinada dos tres modos.

Nao abre banco, nao baixa modelo e nao chama um servico. A mesma conta
alimenta o SQL em `embeddings.store` e o gabarito sintetico.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

MODES = ("vector", "trigram", "hybrid")


def retrieval_weights(
    mode: str,
    *,
    has_term: bool,
    name_weight: float = 0.4,
    text_weight: float = 0.6,
    prefix_weight: float = 0.4,
) -> tuple[float, float, float, float]:
    """Coeficientes de vetor, nome, texto e prefixo.

    Vetor usa so o cosseno. Trigrama usa nome, texto e prefixo. Hibrido soma
    os quatro. Sem termo de consulta, os tres sinais lexicais ficam em zero.
    """
    if mode not in MODES:
        raise ValueError(f"modo invalido: {mode}")
    lexical = bool(has_term) and mode in ("trigram", "hybrid")
    vector_weight = 0.0 if mode == "trigram" else 1.0
    if not lexical:
        return (vector_weight, 0.0, 0.0, 0.0)
    return (
        vector_weight,
        float(name_weight),
        float(text_weight),
        float(prefix_weight),
    )


def combined_score(
    vector_score: float,
    name_score: float,
    text_score: float,
    prefix_hit: int,
    weights: Sequence[float],
) -> float:
    """Aplica os quatro coeficientes. A ordem e vetor, nome, texto, prefixo."""
    vector_w, name_w, text_w, prefix_w = weights
    return (
        vector_w * float(vector_score)
        + name_w * float(name_score)
        + text_w * float(text_score)
        + prefix_w * int(prefix_hit)
    )


def recall_at_k(relevant: Iterable[str], ranked: Sequence[str], k: int) -> float:
    """Fracao dos itens certos que aparecem nas primeiras k posicoes."""
    truth = set(relevant)
    if not truth or k <= 0:
        return 0.0
    return len(truth & set(ranked[:k])) / len(truth)


def reciprocal_rank(relevant: Iterable[str], ranked: Sequence[str]) -> float:
    """1 dividido pela posicao do primeiro item certo. Zero se nenhum aparece."""
    truth = set(relevant)
    for index, item in enumerate(ranked, start=1):
        if item in truth:
            return 1.0 / index
    return 0.0


def rank_ids(candidates: Sequence[Mapping[str, Any]], weights: Sequence[float]) -> list[str]:
    """Ordena por nota decrescente e, no empate, pelo id crescente."""
    scored = [
        (
            combined_score(
                row.get("vector_score", 0.0),
                row.get("name_score", 0.0),
                row.get("text_score", 0.0),
                row.get("prefix_hit", 0),
                weights,
            ),
            str(row["id"]),
        )
        for row in candidates
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item_id for _, item_id in scored]


def compare_gabarito(gabarito: Mapping[str, Any]) -> dict[str, Any]:
    """Calcula recall@k e MRR de cada modo sobre um gabarito ja pontuado.

    Os candidatos trazem as quatro notas prontas. Isto mede a formula, nao o
    indice de empresas.
    """
    k = int(gabarito.get("k", 5))
    raw_weights = gabarito.get("weights") or {}
    name_weight = float(raw_weights.get("name", 0.4))
    text_weight = float(raw_weights.get("text", 0.6))
    prefix_weight = float(raw_weights.get("prefix", 0.4))
    questions_out: list[dict[str, Any]] = []
    totals = {mode: {"recall_at_k": 0.0, "mrr": 0.0} for mode in MODES}

    for question in gabarito["questions"]:
        relevant = [str(item) for item in question["relevant_ids"]]
        candidates = question["candidates"]
        measured: dict[str, Any] = {}
        for mode in MODES:
            weights = retrieval_weights(
                mode,
                has_term=True,
                name_weight=name_weight,
                text_weight=text_weight,
                prefix_weight=prefix_weight,
            )
            ranked = rank_ids(candidates, weights)
            recall = recall_at_k(relevant, ranked, k)
            mrr = reciprocal_rank(relevant, ranked)
            totals[mode]["recall_at_k"] += recall
            totals[mode]["mrr"] += mrr
            measured[mode] = {
                "recall_at_k": recall,
                "mrr": mrr,
                "ranked_ids": ranked,
            }
        questions_out.append(
            {
                "id": question["id"],
                "relevant_ids": relevant,
                "modes": measured,
            }
        )

    count = len(questions_out)
    means = {
        mode: {
            "recall_at_k": (totals[mode]["recall_at_k"] / count) if count else 0.0,
            "mrr": (totals[mode]["mrr"] / count) if count else 0.0,
        }
        for mode in MODES
    }
    return {
        "kind": gabarito.get("kind", "sintetico"),
        "k": k,
        "questions": len(questions_out),
        "means": means,
        "detail": questions_out,
    }
