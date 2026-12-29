"""Modos de busca e medidas do gabarito sintetico. Sem banco e sem modelo."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from embeddings.store import build_search_query
from retrieval.metrics import (
    combined_score,
    compare_gabarito,
    recall_at_k,
    reciprocal_rank,
    retrieval_weights,
)

ROOT = Path(__file__).resolve().parents[1]


def test_pesos_dos_tres_modos() -> None:
    assert retrieval_weights("vector", has_term=True) == (1.0, 0.0, 0.0, 0.0)
    assert retrieval_weights("trigram", has_term=True) == (0.0, 0.4, 0.6, 0.4)
    assert retrieval_weights("hybrid", has_term=True) == (1.0, 0.4, 0.6, 0.4)
    assert retrieval_weights("hybrid", has_term=False) == (1.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="modo invalido"):
        retrieval_weights("bm25", has_term=True)


def test_nota_hibrida_soma_os_quatro_sinais() -> None:
    weights = retrieval_weights("hybrid", has_term=True)
    assert combined_score(0.5, 1.0, 0.0, 0, weights) == pytest.approx(0.9)
    assert combined_score(0.1, 1.0, 0.5, 1, retrieval_weights("trigram", has_term=True)) == pytest.approx(1.1)


def test_recall_e_mrr() -> None:
    assert recall_at_k(["a", "b"], ["a", "c", "d", "e", "f"], 5) == 0.5
    assert reciprocal_rank(["a", "b"], ["c", "d", "a"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a"], ["b", "c"]) == 0.0
    assert recall_at_k([], ["a"], 5) == 0.0


def test_sql_hibrido_mantem_os_13_placeholders() -> None:
    sql, params = build_search_query(
        table="company_embeddings",
        vector_literal="[0.1,0.2]",
        query_text="Alfa Meios",
        filters={},
        top_k=5,
        mode="hybrid",
    )
    assert sql.count("%s") == len(params) == 12
    assert "1 * (1 - (embedding <=> %s::vector))" in sql
    assert params[4:11] == ["[0.1,0.2]", 0.4, "Alfa Meios", 0.6, "Alfa Meios", 0.4, "Alfa Meios%"]


def test_sql_vetor_zera_os_pesos_lexicais() -> None:
    sql, params = build_search_query(
        table="company_embeddings",
        vector_literal="[0.1]",
        query_text="Alfa",
        filters={},
        top_k=5,
        mode="vector",
    )
    assert "embedding <=>" in sql
    assert params[5:11] == [0.0, "Alfa", 0.0, "Alfa", 0.0, "Alfa%"]


def test_sql_trigrama_nao_consulta_o_vetor() -> None:
    sql, params = build_search_query(
        table="company_embeddings",
        vector_literal="[0.1]",
        query_text="Alfa",
        filters={"uf": "sp"},
        top_k=5,
        mode="trigram",
    )
    assert "embedding <=>" not in sql
    assert "0::float AS vector_score" in sql
    assert params[0] == "Alfa"
    assert params[3] == "SP"
    assert 0.4 in params and 0.6 in params


def test_gabarito_sintetico_separa_os_modos() -> None:
    gabarito = json.loads((ROOT / "eval" / "gabarito.json").read_text(encoding="utf-8"))
    report = compare_gabarito(gabarito)
    by_id = {item["id"]: item["modes"] for item in report["detail"]}

    assert by_id["nome"]["vector"]["recall_at_k"] == 0.0
    assert by_id["nome"]["trigram"]["recall_at_k"] == 1.0
    assert by_id["sentido"]["vector"]["mrr"] == 1.0
    assert by_id["sentido"]["trigram"]["recall_at_k"] == 0.0
    assert by_id["ambos"]["hybrid"]["mrr"] == 1.0
    assert by_id["parcial"]["vector"]["recall_at_k"] == 0.5
    assert by_id["parcial"]["hybrid"]["recall_at_k"] == 1.0
    assert report["kind"] == "sintetico"
    for mode in ("vector", "trigram", "hybrid"):
        assert 0.0 <= report["means"][mode]["recall_at_k"] <= 1.0
        assert 0.0 <= report["means"][mode]["mrr"] <= 1.0
