FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libhdf5-dev \
    libgomp1 \
    curl \
    && rm- rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml uv.lock* ./
RUN if [ -f uv.lock ]; then \
        uv pip install --system --no-cache -r <(uv export --no-hashes --no-dev); \
    else \
        uv pip install --system --no-cache \
            torch torchvision torchaudio \
            numpy pandas scipy pyarrow h5py scikit-learn \
            matplotlib seaborn pyyaml shap streamlit mlflow; \
    fi

COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/ ./scripts/

EXPOSE 8501

CMD ["python", "scripts/run_experimet.py", "--help"]