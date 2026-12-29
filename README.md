# RAG Financial Pipeline

I combined vector search with name matching because a short company name can get lost in a long question.

> I answer questions about Brazilian companies and banks from public government data. The pipeline ingests that data, builds local multilingual embeddings in pgvector, searches with vectors and names, and exposes a FastAPI endpoint that answers with an LLM.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.170-009688?style=flat-square&logo=fastapi&logoColor=white)
![pgvector](https://img.shields.io/badge/pgvector-PostgreSQL-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![OpenRouter](https://img.shields.io/badge/OpenRouter-multi--model-000000?style=flat-square)
[![CI](https://github.com/devviniciusfmk-sys/rag-financial-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/devviniciusfmk-sys/rag-financial-pipeline/actions/workflows/ci.yml)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=flat-square&logo=docker&logoColor=white)

## What it does

I ingest public data from **3 Brazilian government sources**, generate local embeddings, store them in pgvector, and expose a FastAPI that answers natural language questions about companies, banks, and financial institutions.

```
POST /ask → "Which banks participate in Open Finance?"
            "What is the largest fintech in São Paulo?"
            "Show companies with CNAE 6201 in Rio Grande do Sul"
```

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      Data Sources                       │
│    Receita Federal  │  CVM  │  Bacen Open Finance       │
└────────────────────────┬────────────────────────────────┘
                         │  ingestion/downloader.py
                         │  (tqdm + tenacity retry + atomic .part)
                         ▼
              ingestion/cleaner.py
              (latin-1 CSV, CNPJ check digit, chunking)
                         │
                         ▼
              embeddings/generator.py
              (paraphrase-multilingual-MiniLM-L12-v2 · 384 dims · batches of 32)
                         │
                         ▼
              embeddings/store.py
              (pgvector · ivfflat on cosine distance · idempotent upsert)
                         │
                         ▼
              retrieval/search.py
              (hybrid: distance pool + lexical pool, then shared weights)
                         │
                         ▼
              pipeline/chain.py
              (OpenRouter · primary + fallback model · tenacity)
                         │
                         ▼
              api/main.py + routes.py
              (FastAPI · CORS · X-Process-Time · lifespan warm-up)
```

## Dashboard

A local Metabase dashboard over 22,637 indexed records
from Receita Federal, CVM and Bacen Open Finance.

![Dashboard](docs/dashboard-preview.jpg)

> Run locally: `docker compose up -d` → http://localhost:3001
> Card queries: [`docs/dashboard-queries.sql`](docs/dashboard-queries.sql)

## Data Sources

| Source | What it contains | Volume |
|---|---|---|
| Receita Federal — Empresas | 50M+ CNPJs, company name, size, share capital | ~10GB full |
| Receita Federal — Estabelecimentos | State (UF), CNAE and registration status | ~15GB full |
| CVM | Registry of listed companies (companhias abertas), as a CSV | one file |
| Bacen Open Finance | Banks and fintechs in the Open Finance ecosystem, as JSON | ~5MB |

## Quick Start

The Docker image uses the Linux x86_64 CPU lock for Python 3.11. The app profile and the example environment both default to `paraphrase-multilingual-MiniLM-L12-v2`.

```bash
git clone https://github.com/devviniciusfmk-sys/rag-financial-pipeline
cd rag-financial-pipeline

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Set OPENROUTER_API_KEY in .env

docker compose up -d
docker compose ps    # wait for "healthy"
```

### CPU dependency lock

The Linux lock records the packages installed in the Python 3.11 CPU environment. This is why it pins `filelock==4.6.1` and `markupsafe==3.0.3`, both older than in the previous lock. Other platforms should install `requirements.txt`. The lock header includes a command to regenerate it. It needs [uv](https://docs.astral.sh/uv/) and may change versions.

## Build the index

Receita Federal here is slice 0 of two ZIPs, Empresas and Estabelecimentos. CVM is a CSV and Bacen Open Finance is JSON. This step does not download the other Receita slices.

```bash
# Keep up to 20,000 Receita companies and read up to 20,000 CVM rows.
# Matching Receita records may require scanning both ZIPs in full.
# The Open Finance JSON is always read in full.
python -m scripts.build_index --limit 20000

# Remove the limit. Reuse valid local files and download missing or invalid ones.
python -m scripts.build_index --limit 0
```

### Upgrading an existing Compose index

This applies if you indexed inside the `api` container with the old Compose default, `all-MiniLM-L6-v2`. Both models produce 384-dimensional vectors, so the database accepts a mixture even though their similarity scores are unreliable. Stop the API, rebuild every embedding in the same database, then start it with the new model:

```bash
docker compose --profile app stop api
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2 docker compose --profile app run --rm --build api \
  python -m scripts.build_index --reset --limit 20000
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2 docker compose --profile app up -d
```

`--reset` empties the table before indexing, so keep the API stopped until the rebuild finishes. Use the same sources and row limit as your original run (`--full` if you indexed everything).

To keep the current index and the old model instead, start the API with `EMBEDDING_MODEL=all-MiniLM-L6-v2 docker compose --profile app up -d --build`, or set that variable in `.env`.

## Run the API

```bash
uvicorn api.main:app --reload --port 8000
# Docs at http://localhost:8000/docs
```

## Endpoints

| Method | Route | Description |
|---|---|---|
| `GET` | `/health` | DB, model and LLM status |
| `POST` | `/ask` | Natural language question over company data |
| `GET` | `/search?q=instituicao%20de%20pagamento&limit=5` | Search words from the legal name or the chunk text |
| `GET` | `/companies?uf=RS&porte=01` | Filter companies by state, size, CNAE |
| `GET` | `/stats` | Total records by source, last ingestion time |

```bash
curl -s localhost:8000/stats

curl -s "localhost:8000/search?q=instituicao%20de%20pagamento&limit=5"

curl -s localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which banks participate in Open Finance?"}'
```

## Multi-model LLM Routing

The pipeline uses OpenRouter with automatic fallback:

```
Primary model (nvidia/nemotron-3-ultra-550b-a55b:free)
        ↓ rate limit / timeout / unavailable
Fallback model (google/gemma-4-31b-it:free)
        ↓ both fail
RuntimeError with full context preserved
```

The response includes `model` and `fallback_used`.

I can match a trade name only if it was indexed. Search uses the legal name, the chunk text, and `metadata.nome_fantasia` when that field is already stored. Open Finance `CustomerFriendlyName` is kept for a future ingest, and that ingest was not run.

## Retrieval comparison

Three modes share one score: `vector` (cosine only), `trigram` (company name, stored trade name, chunk text and exact prefix) and `hybrid` (all four). The default stays hybrid.

### Measured results on the CVM sample

On 29 December 2026, GitHub Actions measured the three modes on 35 questions and 652 companies with `paraphrase-multilingual-MiniLM-L12-v2`. The PR head was `a74d3df`. The report records `e803502`, the temporary merge commit that GitHub tested. [Benchmark run 52578514384](https://github.com/devviniciusfmk-sys/rag-financial-pipeline/actions/runs/52578514384)

| Mode | Recall@5 | MRR@5 | MRR@50 |
| --- | ---: | ---: | ---: |
| vector | 0.7429 | 0.7238 | 0.7310 |
| trigram | 0.9571 | 0.9714 | 0.9736 |
| hybrid | 0.9643 | 0.9714 | 0.9732 |

Of the 35 questions, 32 ask for one specific company, usually by its legal name, trade name or abbreviation. The other three ask for all companies in a sector. The scores therefore mostly reflect company lookup by name. [Benchmark questions and expected CNPJs](benchmarks/cvm/questions.json)

### Reproduce the measurement

The [CVM search benchmark](.github/workflows/search-benchmark.yml) builds the CPU image, indexes 652 real CVM companies in a fresh pgvector database, and sends 35 Portuguese questions to `GET /search` in each of the three modes. It runs on pull requests and supports manual runs. The public embedding model runs in the container. Search requires no OpenRouter key.

The **cvm-search-metrics** artifact contains the expected and returned CNPJs for every request, the model reported by the running API, the commit and the input file hashes. A failed request or an incomplete index fails the run. Metrics for the larger, three-source index are still unmeasured.

The [benchmark corpus](benchmarks/cvm/companies.csv) contains the first active record per 14-digit CNPJ in the [CVM public company registry](https://dados.cvm.gov.br/dados/CIA_ABERTA/CAD/DADOS/cad_cia_aberta.csv) snapshot used here (source CSV SHA-256 `37cd4365370c87b67dd47fc7ca56502936f2acf486ce5292583b8f17734b1118`). It keeps the legal and trade names, company identifiers, registration status, sector and state. Each sector question includes every matching CNPJ in this snapshot.

Recall@5 is the fraction of expected companies in the first five results, averaged over questions. MRR gives each question the reciprocal of the first correct rank, or zero for a miss. The benchmark sends separate requests for limits 5 and 50 because the hybrid candidate pool depends on the limit.

## Test Suite

```bash
pip install -r requirements-dev.txt
pytest
pytest tests/test_cleaner.py -v
```

| File | Tests | Covers |
|---|---|---|
| `test_cleaner.py` | 57 | CNPJ check digit, capital parsing, chunking, Estabelecimentos join, round-trip |
| `test_embeddings.py` | 15 | Shape (n,384), float32, normalized, batch processing |
| `test_embedding_model_default.py` | 11 | The report follows the same model rules as the app settings |
| `test_api.py` | 20 | All endpoints, CORS, 422/500/502/503 error handling |
| `test_chain.py` | 13 | Fallback, no-context guard, invalid key, all-fail |
| `test_downloader.py` | 12 | RFB share discovery, URL building, zip/JSON validation, zip-slip |
| `test_retrieval_modes.py` | 9 | Search modes, SQL ranking, exact CNPJ filters, recall and reciprocal rank |

No database or API key required to run tests. The embedding tests download the model once and are skipped when it is not available.

## Database Schema

Table `company_embeddings`:

| Column | Type | Notes |
|---|---|---|
| `id` | BIGSERIAL PK | |
| `cnpj` | VARCHAR(14) | normalized, no punctuation |
| `text_chunk` | TEXT | human-readable company description |
| `embedding` | vector(384) | paraphrase-multilingual-MiniLM-L12-v2 |
| `metadata` | JSONB | source, uf, cnae, porte, situacao, and nome_fantasia when the source stored a trade name |
| `created_at` | TIMESTAMPTZ | |

Indexes: `ivfflat (embedding vector_cosine_ops)` for `ORDER BY embedding <=> query`, GIN on `metadata`, unique on `(cnpj, md5(text_chunk))`. Vector mode and the hybrid vector pool use that distance order. The summed score only re-ranks the union of that pool and a lexical pool. This path was not run on the company index. The unique key keeps ingestion idempotent.

## Key Engineering Decisions

**Why local embeddings?** I kept `paraphrase-multilingual-MiniLM-L12-v2` because it runs on CPU, costs $0, and produces 384-dim vectors. The English-only `all-MiniLM-L6-v2` scored 0.34 on a query as direct as "Nu Pagamentos", so Portuguese needs a multilingual model.

**Why hybrid search?** I add three lexical signals to the cosine: word similarity on the legal name and on `metadata.nome_fantasia`, in both directions, so a long question can still match a short name; word similarity of the query against the chunk text; and a prefix bonus when the legal name starts with the term. I use `word_similarity` instead of whole-string `similarity`. Vector mode orders by cosine distance so the ivfflat index can apply. Hybrid keeps a nearest-vector pool with that same order and a lexical pool, then re-ranks the union with the shared weights. See the [CVM benchmark results](#measured-results-on-the-cvm-sample) for the measured effect on retrieval.

**Why separate embed text from display text?** I give every chunk the same template, and that boilerplate dominated the vector: short queries landed far from every document. The embedded text carries only the discriminating content ("Nu Pagamentos S.A. - instituicao de pagamento, Open Finance, segmento S1/S2"), while the readable template is what the API returns.

**Why pgvector over FAISS?** I wanted persistent storage, SQL filters and idempotent upserts.

**Why OpenRouter?** I use one API key for many models, with failover between providers. The pipeline stays model-agnostic.

**Why idempotent upsert?** I can re-run ingestion without creating duplicates. The `md5(text_chunk)` unique constraint makes the index rebuild-safe.

## Author

**Vinicius Fernandes**, Senior AI Engineer

vinicius@ambern.dev

[LinkedIn](https://www.linkedin.com/in/viniciusfmk36) · [GitHub](https://github.com/devviniciusfmk-sys)
