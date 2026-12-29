"""Modelo efetivo, na mesma ordem do app, sem carregar pesos e sem Docker.

A variável de ambiente vence o .env, e o .env vence o padrão do config.py.
O Compose usa essa mesma variável quando ela existe. O nome esperado é o
multilíngue. Ambiente diferente ou fontes divergentes: o relatório recusa.
"""

from __future__ import annotations

import re
from typing import Mapping

FONTES = ("docker-compose.yml", "config.py", ".env.example")
ESPERADO = "paraphrase-multilingual-MiniLM-L12-v2"


def ler_nomes(compose: str, config: str, exemplo: str) -> dict[str, str]:
    """Extrai o padrão de cada fonte. Falha se alguma não declarar o modelo."""
    compose_match = re.search(
        r"EMBEDDING_MODEL:\s*\$\{EMBEDDING_MODEL:-([^}]+)\}",
        compose,
    )
    config_match = re.search(
        r'default="([^"]+)",\s*alias="EMBEDDING_MODEL"',
        config,
    )
    exemplo_match = re.search(r"^EMBEDDING_MODEL=(\S+)\s*$", exemplo, re.MULTILINE)
    found = {
        "docker-compose.yml": None if compose_match is None else compose_match.group(1),
        "config.py": None if config_match is None else config_match.group(1),
        ".env.example": None if exemplo_match is None else exemplo_match.group(1),
    }
    missing = [name for name, value in found.items() if not value]
    if missing:
        raise ValueError("fonte sem modelo: " + ", ".join(missing))
    return {name: str(value) for name, value in found.items()}


def _valor_modelo(mapa: Mapping[str, str | None]) -> str | None:
    """Última chave EMBEDDING_MODEL, sem diferenciar maiúsculas. Vazio conta."""
    achado: str | None = None
    presente = False
    for chave, valor in mapa.items():
        if chave.lower() != "embedding_model" or valor is None:
            continue
        achado = valor
        presente = True
    if not presente:
        return None
    return achado


def ler_troca(ambiente: Mapping[str, str] | None, dotenv: str | None) -> tuple[str | None, str]:
    """Resolve EMBEDDING_MODEL como o config.py: ambiente, depois .env, depois o código.

    O .env passa pelo mesmo leitor do pydantic-settings (python-dotenv):
    export, espaços no "=", comentário na linha, aspas e maiúsculas misturadas.
    Variável presente e vazia não volta ao padrão do código.
    """
    if ambiente is not None:
        valor = _valor_modelo(ambiente)
        if valor is not None:
            return valor, "variável de ambiente"
    if dotenv:
        from io import StringIO

        from dotenv import dotenv_values

        valor = _valor_modelo(dotenv_values(stream=StringIO(dotenv)))
        if valor is not None:
            return valor, "arquivo .env"
    return None, "código"


def avaliar(
    compose: str,
    config: str,
    exemplo: str,
    ambiente: Mapping[str, str] | None = None,
    dotenv: str | None = None,
) -> dict[str, object]:
    """Aceita só o modelo esperado. Recusa troca por ambiente e divergência no código."""
    fontes = ler_nomes(compose, config, exemplo)
    troca, origem = ler_troca(ambiente, dotenv)
    distintos = set(fontes.values())
    if troca is None and len(distintos) != 1:
        return {
            "status": "rejeitado",
            "modelo_efetivo": None,
            "fontes": fontes,
            "origem": origem,
            "motivo": "as fontes do código divergem",
        }
    efetivo = troca if troca is not None else next(iter(distintos))
    motivos: list[str] = []
    if len(distintos) != 1 or next(iter(distintos)) != ESPERADO:
        motivos.append("as fontes do código divergem" if len(distintos) != 1 else "o código não nomeia o modelo esperado")
    if efetivo != ESPERADO:
        motivos.append("o modelo efetivo não é o esperado")
    if motivos:
        return {
            "status": "rejeitado",
            "modelo_efetivo": efetivo,
            "fontes": fontes,
            "origem": origem,
            "motivo": "; ".join(motivos),
        }
    return {
        "status": "aceito",
        "modelo_efetivo": efetivo,
        "fontes": fontes,
        "origem": origem,
        "motivo": "",
    }


def renderizar(relatorio: Mapping[str, object]) -> str:
    """Texto do relatório. Sem tabela de recall."""
    status = str(relatorio["status"])
    fontes = relatorio["fontes"]
    assert isinstance(fontes, Mapping)
    linhas = [
        "# Modelo efetivo do app",
        "",
        f"Status: {status}.",
        f"Modelo efetivo: {relatorio['modelo_efetivo'] or 'nenhum'}.",
        f"Origem: {relatorio.get('origem', 'código')}.",
        "",
        "Fontes lidas no código:",
    ]
    for nome in FONTES:
        linhas.append(f"- {nome}: {fontes[nome]}")
    linhas.append("")
    if status == "rejeitado":
        linhas.append(
            "Inconsistência recusada. O modelo que o app usa não é "
            f"{ESPERADO}, ou as fontes do código não concordam com ele."
        )
    else:
        linhas.append(
            "As três fontes e a configuração resolvida nomeiam "
            f"{ESPERADO}. Esse é o modelo efetivo do app."
        )
    linhas.append("")
    return "\n".join(linhas)
