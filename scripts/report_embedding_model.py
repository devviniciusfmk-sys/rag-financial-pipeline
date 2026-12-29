"""Grava o relatório do modelo que o app vai usar.

A resolução é a do app: variável de ambiente, depois .env, depois o código.
Sai com código 1 quando esse modelo não é o esperado. Não carrega modelo.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.embedding_model import avaliar, renderizar  # noqa: E402

RELATORIO = ROOT / "eval" / "MODELO-EFETIVO.md"


def main() -> int:
    dotenv_path = ROOT / ".env"
    dotenv = dotenv_path.read_text(encoding="utf-8") if dotenv_path.is_file() else None
    relatorio = avaliar(
        (ROOT / "docker-compose.yml").read_text(encoding="utf-8"),
        (ROOT / "config.py").read_text(encoding="utf-8"),
        (ROOT / ".env.example").read_text(encoding="utf-8"),
        os.environ,
        dotenv,
    )
    RELATORIO.parent.mkdir(parents=True, exist_ok=True)
    RELATORIO.write_text(renderizar(relatorio), encoding="utf-8")
    print(f"{relatorio['status']}: {relatorio['modelo_efetivo'] or 'nenhum'}")
    return 0 if relatorio["status"] == "aceito" else 1


if __name__ == "__main__":
    raise SystemExit(main())
