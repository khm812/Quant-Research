# Multi-arch (linux/arm64 Ampere A1 & linux/amd64) Dockerfile for Oracle Cloud
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Asia/Seoul \
    GRAVITY_DASHBOARD_HOST=0.0.0.0 \
    GRAVITY_DASHBOARD_PORT=8000

# libgomp1 is required by LightGBM on both x86_64 and aarch64 Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    ca-certificates \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

RUN pip install --upgrade pip && pip install .

RUN mkdir -p /app/data /app/artifacts

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

CMD ["gravity", "up", "configs/upbit_4h_ensemble.yaml", "--mode", "paper"]
