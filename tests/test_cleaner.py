"""Testes de `ingestion.cleaner` com fixtures sinteticas das tres fontes."""

from __future__ import annotations

import json

import pytest

from ingestion.cleaner import (
    NOT_INFORMED,
    build_chunk_text,
    clean_text,
    dedupe_chunks,
    format_capital,
    format_cnpj,
    load_chunks,
    map_porte,
    map_situacao,
    normalize_cnpj,
    parse_capital,
    save_chunks,
)


# --------------------------------------------------------------------------- #
# Normalizacao de CNPJ (inclui calculo de digito verificador)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ("00000000", "00000000000191"),  # CNPJ basico do Banco do Brasil + DV
        ("11111111", "11111111000191"),
        ("18.236.120/0001-58", "18236120000158"),
        ("18236120000158", "18236120000158"),
        ("60.701.190/0001-04", "60701190000104"),
    ],
)
def test_normalize_cnpj_calcula_digito_verificador(entrada: str, esperado: str) -> None:
    assert normalize_cnpj(entrada) == esperado


def test_normalize_cnpj_valores_vazios() -> None:
    assert normalize_cnpj(None) == ""
    assert normalize_cnpj("") == ""
    assert normalize_cnpj("sem digitos") == ""


def test_normalize_cnpj_sem_padding_para_matriz() -> None:
    # Fontes que ja trazem o CNPJ completo nao devem ganhar sufixo 0001.
    assert normalize_cnpj("123", pad_to_matriz=False) == "00000000000123"


def test_format_cnpj_aplica_mascara() -> None:
    assert format_cnpj("00000000000191") == "00.000.000/0001-91"


# --------------------------------------------------------------------------- #
# Campos numericos e categoricos
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ("90000000000,00", 90000000000.0),
        ("1.000.000,00", 1000000.0),
        ("10000", 10000.0),
        (1234.5, 1234.5),
        ("", 0.0),
        (None, 0.0),
        ("texto invalido", 0.0),
    ],
)
def test_parse_capital(entrada, esperado: float) -> None:
    assert parse_capital(entrada) == esperado


def test_format_capital_usa_padrao_brasileiro() -> None:
    assert format_capital(1234567.5) == "1.234.567,50"
    assert format_capital(0.0) == "0,00"


def test_map_porte_e_situacao() -> None:
    assert map_porte("01").startswith("Micro")
    assert map_porte("03").startswith("Empresa de Pequeno Porte")
    assert map_porte("05").startswith("Demais")
    assert map_situacao("02") == "Ativa"
    assert map_situacao("08") == "Baixada"
    assert map_situacao("ATIVO") == "Ativa"


# --------------------------------------------------------------------------- #
# Limpeza de texto
# --------------------------------------------------------------------------- #
def test_clean_text_remove_controle_e_espacos() -> None:
    assert clean_text("  BANCO   DO\x07 BRASIL  ", title_case=True) == "Banco Do Brasil"


def test_clean_text_trata_nulos() -> None:
    assert clean_text(None) == NOT_INFORMED
    assert clean_text("") == NOT_INFORMED
    assert clean_text("nan") == NOT_INFORMED
    assert clean_text("-") == NOT_INFORMED
    assert clean_text("", default="") == ""


def test_clean_text_preserva_acentos() -> None:
    assert clean_text("ASSOCIAÇÃO SÃO JOÃO") == "ASSOCIAÇÃO SÃO JOÃO"


def test_build_chunk_text_contem_todos_os_campos() -> None:
    texto = build_chunk_text(
        razao_social="Nu Pagamentos S.A.",
        cnpj="18236120000158",
        situacao="Ativa",
        cnae="Servicos Financeiros",
        porte="Demais",
        uf="SP",
        capital=1000.0,
    )
    for token in ("Empresa:", "CNPJ:", "Situacao:", "CNAE:", "Porte:", "UF:", "Capital: R$"):
        assert token in texto
    assert "1.000,00" in texto


# --------------------------------------------------------------------------- #
# Leitura das fontes
# --------------------------------------------------------------------------- #
def test_load_receita_federal_le_zip_latin1(cleaner_with_raw) -> None:
    df = cleaner_with_raw.load_receita_federal(limit=100)
    # 3 linhas no CSV, mas a de razao social vazia e descartada
    assert len(df) == 2
    assert df.iloc[0]["cnpj"] == "00000000000191"
    assert df.iloc[0]["razao_social"] == "Banco Do Brasil Sa"
    assert df.iloc[0]["capital_social_num"] == 90000000000.0
    assert df.iloc[1]["porte_cod"] == "01"


def test_load_cvm_le_csv_com_cabecalho(cleaner_with_raw) -> None:
    df = cleaner_with_raw.load_cvm()
    assert len(df) == 2
    assert set(df["cnpj"]) == {"00000000000191", "18236120000158"}
    assert set(df["uf"]) == {"DF", "SP"}
    assert df.iloc[0]["situacao_desc"] == "Ativa"


def test_load_bacen_descarta_registro_sem_cnpj(cleaner_with_raw) -> None:
    df = cleaner_with_raw.load_bacen()
    assert len(df) == 2  # o terceiro item do JSON nao tem CNPJ
    assert "18236120000158" in set(df["cnpj"])
    assert df.iloc[0]["source"] == "bacen"


def test_load_fonte_ausente_retorna_vazio(tmp_path, monkeypatch) -> None:
    from ingestion import cleaner

    monkeypatch.setattr(cleaner, "RAW_DIR", tmp_path)
    assert cleaner.load_receita_federal(limit=10).empty
    assert cleaner.load_cvm().empty
    assert cleaner.load_bacen().empty


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def test_build_all_chunks_agrega_as_tres_fontes(cleaner_with_raw) -> None:
    chunks = cleaner_with_raw.build_all_chunks(limit=100)

    contagem: dict[str, int] = {}
    for chunk in chunks:
        fonte = chunk.metadata["source"]
        contagem[fonte] = contagem.get(fonte, 0) + 1

    assert contagem == {"receita_federal": 2, "cvm": 2, "bacen": 2}
    assert len(chunks) == 6


def test_chunk_tem_formato_e_metadata_esperados(cleaner_with_raw) -> None:
    chunks = cleaner_with_raw.build_all_chunks(limit=100)
    chunk = chunks[0]

    assert len(chunk.cnpj) == 14 and chunk.cnpj.isdigit()
    for token in ("Empresa:", "CNPJ:", "Situacao:", "CNAE:", "Porte:", "UF:", "Capital: R$"):
        assert token in chunk.text
    for chave in ("razao_social", "cnpj_formatado", "situacao", "cnae", "porte", "uf",
                  "capital_social", "source"):
        assert chave in chunk.metadata


def test_dedupe_chunks_preserva_ordem(cleaner_with_raw) -> None:
    chunks = cleaner_with_raw.build_all_chunks(limit=100)
    assert dedupe_chunks(chunks + chunks) == chunks


def test_save_e_load_chunks_roundtrip(cleaner_with_raw, tmp_path) -> None:
    chunks = cleaner_with_raw.build_all_chunks(limit=100)
    destino = tmp_path / "chunks.jsonl"

    save_chunks(chunks, destino)
    assert destino.exists()

    linhas = destino.read_text(encoding="utf-8").strip().splitlines()
    assert len(linhas) == len(chunks)
    assert set(json.loads(linhas[0])) == {"cnpj", "text", "metadata", "embed_text"}

    recarregados = list(load_chunks(destino))
    assert recarregados == chunks


def test_load_chunks_arquivo_inexistente(tmp_path) -> None:
    assert list(load_chunks(tmp_path / "nao-existe.jsonl")) == []


# --------------------------------------------------------------------------- #
# Semantica do limite (--limit N / --limit 0 / --full)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [(None, None), (0, None), (-1, None), (1, 1), (20000, 20000)],
)
def test_resolve_limit(entrada, esperado) -> None:
    from ingestion.cleaner import _resolve_limit

    assert _resolve_limit(entrada) == esperado


def test_limite_zero_le_tudo_e_limite_positivo_corta(cleaner_with_raw) -> None:
    # limit=1 corta cada fonte tabular em 1 linha; bacen (JSON) nao usa limite
    poucos = cleaner_with_raw.build_all_chunks(limit=1)
    assert len(poucos) == 4

    # limit=0 (equivalente a --full) le todos os registros
    todos = cleaner_with_raw.build_all_chunks(limit=0)
    assert len(todos) == 6


# --------------------------------------------------------------------------- #
# Enriquecimento com Estabelecimentos (UF, CNAE, situacao cadastral)
# --------------------------------------------------------------------------- #
def test_estabelecimentos_preenchem_uf_e_cnae(cleaner_with_estab) -> None:
    df = cleaner_with_estab.load_receita_federal(limit=100).set_index("cnpj_basico")

    assert df.loc["00000000", "uf"] == "DF"
    assert df.loc["00000000", "cnae_fiscal_principal"] == "6422100"
    assert df.loc["00000000", "situacao_desc"] == "Ativa"
    assert df.loc["11111111", "uf"] == "RS"
    assert df.loc["11111111", "situacao_desc"] == "Baixada"


def test_estabelecimentos_ignoram_filiais(cleaner_with_estab) -> None:
    # A filial de 11111111 esta em SP; so a matriz (RS) pode valer.
    estab = cleaner_with_estab._load_rfb_estabelecimentos(limit=None)
    assert set(estab["cnpj_basico"]) == {"00000000", "11111111", "99999999"}
    assert estab.set_index("cnpj_basico").loc["11111111", "uf"] == "RS"


def test_uf_real_chega_ao_chunk(cleaner_with_estab) -> None:
    chunks = [
        c
        for c in cleaner_with_estab.build_all_chunks(limit=100)
        if c.metadata["source"] == "receita_federal"
    ]
    ufs = {c.metadata["uf"] for c in chunks}

    assert ufs == {"DF", "RS"}
    assert NOT_INFORMED not in ufs
    assert "UF: DF" in next(c.text for c in chunks if c.metadata["uf"] == "DF")


def test_sem_estabelecimentos_uf_fica_nao_informada(cleaner_with_raw) -> None:
    df = cleaner_with_raw.load_receita_federal(limit=100)
    assert set(df["uf"]) == {NOT_INFORMED}


# --------------------------------------------------------------------------- #
# Bacen: cidade nao pode contaminar o campo UF
# --------------------------------------------------------------------------- #
def test_bacen_cidade_vai_para_municipio(cleaner_with_raw) -> None:
    df = cleaner_with_raw.load_bacen()

    assert set(df["uf"]) == {NOT_INFORMED}
    assert "Sao Paulo" in set(df["municipio"])


def test_bacen_municipio_no_metadata_do_chunk(cleaner_with_raw) -> None:
    chunk = next(
        c
        for c in cleaner_with_raw.build_all_chunks(limit=100)
        if c.metadata["source"] == "bacen"
    )
    assert chunk.metadata["municipio"] == "Sao Paulo"
    assert chunk.metadata["uf"] == NOT_INFORMED


# --------------------------------------------------------------------------- #
# Bacen: segmento prudencial separado de porte, municipio normalizado
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ("Sao Paulo, Sp", "Sao Paulo"),
        ("Sao Paulo", "Sao Paulo"),
        ("SAO PAULO, SP", "Sao Paulo"),
        ("Porto Alegre, Rs", "Porto Alegre"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_municipio_remove_uf_anexada(entrada, esperado) -> None:
    from ingestion.cleaner import normalize_municipio

    assert normalize_municipio(entrada) == esperado


def test_bacen_segmento_nao_vira_porte(cleaner_with_raw) -> None:
    df = cleaner_with_raw.load_bacen()

    # "Large" veio do campo Size do diretorio: e segmento, nao porte da Receita.
    assert df.iloc[0]["segmento"] == "Large"
    assert set(df["porte_desc"]) == {"Instituicao financeira"}
    # Sem classificacao de porte da Receita, porte_cod fica vazio (nao '05').
    assert set(df["porte_cod"]) == {""}


def test_bacen_segmento_no_metadata_e_no_texto(cleaner_with_raw) -> None:
    chunk = next(
        c
        for c in cleaner_with_raw.build_all_chunks(limit=100)
        if c.metadata["source"] == "bacen"
    )

    assert chunk.metadata["segmento"] == "Large"
    assert chunk.metadata["porte"] == "Instituicao financeira"
    # o segmento continua dentro do texto embeddado, via campo CNAE
    assert "segmento Large" in chunk.text


def test_build_all_chunks_filtra_por_fonte(cleaner_with_raw) -> None:
    somente_bacen = cleaner_with_raw.build_all_chunks(limit=100, sources=["bacen"])
    assert len(somente_bacen) == 2
    assert {c.metadata["source"] for c in somente_bacen} == {"bacen"}

    duas = cleaner_with_raw.build_all_chunks(limit=100, sources=["cvm", "bacen"])
    assert {c.metadata["source"] for c in duas} == {"cvm", "bacen"}


# --------------------------------------------------------------------------- #
# Texto de embedding separado do texto de exibicao
# --------------------------------------------------------------------------- #
def test_embed_text_descarta_boilerplate_e_campos_vazios() -> None:
    from ingestion.cleaner import build_embed_text

    texto = build_embed_text(
        razao_social="Nu Pagamentos S.A.",
        cnae="Instituicao participante do Open Finance Brasil",
        porte="Instituicao financeira",
        uf=NOT_INFORMED,
        municipio="Sao Paulo",
        segmento="S1/S2",
        situacao="Active",
    )
    assert texto.startswith("Nu Pagamentos S.A. -")
    assert "segmento S1/S2" in texto and "Sao Paulo" in texto
    # nada de rotulos fixos nem campos vazios
    for ausente in ("Empresa:", "CNPJ:", "Capital:", "UF:", NOT_INFORMED):
        assert ausente not in texto


def test_bacen_guarda_nome_amigavel_para_a_proxima_ingestao(tmp_path) -> None:
    from ingestion.cleaner import dataframe_to_chunks, load_bacen

    payload = [
        {
            "OrganisationName": "Companhia Exemplar S.A.",
            "CustomerFriendlyName": "Exemplo Facil",
            "RegistrationNumber": "11222333000181",
            "Status": "Active",
            "City": "Recife",
            "Size": "S4",
        }
    ]
    path = tmp_path / "participants.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    frame = load_bacen(path)
    assert frame.iloc[0]["nome_fantasia"] == "Exemplo Facil"
    chunk = dataframe_to_chunks(frame)[0]
    assert chunk.metadata["nome_fantasia"] == "Exemplo Facil"
    assert "Exemplo Facil" in chunk.embed_text
    assert "Nome fantasia: Exemplo Facil" in chunk.text


def test_embed_text_sem_extras_e_so_o_nome() -> None:
    from ingestion.cleaner import build_embed_text

    assert build_embed_text("Acme Ltda", NOT_INFORMED, NOT_INFORMED, NOT_INFORMED) == "Acme Ltda"


def test_chunk_tem_texto_de_exibicao_e_de_embedding(cleaner_with_raw) -> None:
    chunk = next(
        c
        for c in cleaner_with_raw.build_all_chunks(limit=100)
        if c.metadata["source"] == "bacen"
    )
    # exibicao mantem o template completo
    assert chunk.text.startswith("Empresa:") and "Capital: R$" in chunk.text
    # embedding e enxuto e diferente
    assert chunk.embed_text != chunk.text
    assert "Empresa:" not in chunk.embed_text
    assert chunk.metadata["razao_social"].split()[0] in chunk.embed_text


def test_chunk_sem_embed_text_cai_no_texto_completo() -> None:
    from ingestion.cleaner import Chunk

    c = Chunk(cnpj="00000000000191", text="Empresa: X. CNPJ: Y")
    assert c.embed_text == c.text


def test_roundtrip_preserva_embed_text(cleaner_with_raw, tmp_path) -> None:
    chunks = cleaner_with_raw.build_all_chunks(limit=100)
    destino = tmp_path / "chunks.jsonl"
    save_chunks(chunks, destino)
    recarregados = list(load_chunks(destino))

    assert recarregados == chunks
    assert all(c.embed_text and c.embed_text != c.text for c in recarregados)
