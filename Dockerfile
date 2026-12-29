FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential libpq-dev curl \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.lock.txt .
RUN pip install --no-index --find-links https://download.pytorch.org/whl/cpu/torch/ \
        --only-binary=:all: --no-deps "$(grep '^torch==' requirements.lock.txt)" \
 && pip install --only-binary=:all: --no-deps -r requirements.lock.txt \
 && pip check

COPY . .

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
