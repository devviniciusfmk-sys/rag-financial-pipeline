"""O relatório aceita um modelo só e recusa divergência no código.

Não carrega modelo e não sobe o Docker.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from retrieval.embedding_model import avaliar, renderizar

ROOT = Path(__file__).resolve().parents[1]
ESPERADO = "paraphrase-multilingual-MiniLM-L12-v2"


def _textos() -> tuple[str, str, str]:
    return (
        (ROOT / "docker-compose.yml").read_text(encoding="utf-8"),
        (ROOT / "config.py").read_text(encoding="utf-8"),
        (ROOT / ".env.example").read_text(encoding="utf-8"),
    )


def test_codigo_tem_um_modelo_efetivo() -> None:
    relatorio = avaliar(*_textos())
    assert relatorio["status"] == "aceito"
    assert relatorio["modelo_efetivo"] == ESPERADO
    texto = renderizar(relatorio)
    assert ESPERADO in texto
    assert "recusada" not in texto


def test_relatorio_rejeita_fontes_divergentes() -> None:
    compose, config, exemplo = _textos()
    compose = compose.replace(ESPERADO, "all-MiniLM-L6-v2", 1)
    relatorio = avaliar(compose, config, exemplo)
    assert relatorio["status"] == "rejeitado"
    assert relatorio["modelo_efetivo"] is None
    texto = renderizar(relatorio)
    assert "Inconsistência recusada" in texto
    assert "Recall" not in texto


def test_ambiente_troca_o_modelo_efetivo() -> None:
    relatorio = avaliar(
        *_textos(),
        ambiente={"EMBEDDING_MODEL": "all-MiniLM-L6-v2"},
    )
    assert relatorio["status"] == "rejeitado"
    assert relatorio["modelo_efetivo"] == "all-MiniLM-L6-v2"
    assert relatorio["origem"] == "variável de ambiente"
    texto = renderizar(relatorio)
    assert "Status: rejeitado." in texto
    assert "all-MiniLM-L6-v2" in texto
    assert "Status: aceito." not in texto


def test_ambiente_em_minusculas_troca_o_modelo() -> None:
    relatorio = avaliar(
        *_textos(),
        ambiente={"embedding_model": "all-MiniLM-L6-v2"},
    )
    assert relatorio["status"] == "rejeitado"
    assert relatorio["modelo_efetivo"] == "all-MiniLM-L6-v2"
    assert relatorio["origem"] == "variável de ambiente"


def test_variavel_vazia_nao_volta_ao_padrao() -> None:
    relatorio = avaliar(*_textos(), ambiente={"EMBEDDING_MODEL": ""})
    assert relatorio["status"] == "rejeitado"
    assert relatorio["modelo_efetivo"] == ""
    assert relatorio["origem"] == "variável de ambiente"
    assert "Status: aceito." not in renderizar(relatorio)


@pytest.mark.parametrize(
    ("dotenv", "efetivo", "status"),
    [
        ("EMBEDDING_MODEL=all-MiniLM-L6-v2 # teste\n", "all-MiniLM-L6-v2", "rejeitado"),
        ("EMBEDDING_MODEL = all-MiniLM-L6-v2\n", "all-MiniLM-L6-v2", "rejeitado"),
        ("export EMBEDDING_MODEL=all-MiniLM-L6-v2\n", "all-MiniLM-L6-v2", "rejeitado"),
        (f'EMBEDDING_MODEL="{ESPERADO}"\n', ESPERADO, "aceito"),
        ("Embedding_Model=all-MiniLM-L6-v2\n", "all-MiniLM-L6-v2", "rejeitado"),
    ],
)
def test_dotenv_segue_o_leitor_do_app(dotenv: str, efetivo: str, status: str) -> None:
    relatorio = avaliar(*_textos(), dotenv=dotenv)
    assert relatorio["status"] == status
    assert relatorio["modelo_efetivo"] == efetivo
    assert relatorio["origem"] == "arquivo .env"


def test_ambiente_certo_vence_dotenv_errado() -> None:
    relatorio = avaliar(
        *_textos(),
        ambiente={"EMBEDDING_MODEL": ESPERADO},
        dotenv="EMBEDDING_MODEL=all-MiniLM-L6-v2\n",
    )
    assert relatorio["status"] == "aceito"
    assert relatorio["modelo_efetivo"] == ESPERADO
    assert relatorio["origem"] == "variável de ambiente"
