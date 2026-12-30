"""Pesos dos modos de busca e métricas de recuperação."""

from __future__ import annotations

from typing import Iterable, Sequence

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
