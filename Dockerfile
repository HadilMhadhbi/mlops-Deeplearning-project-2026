# syntax=docker/dockerfile:1
# Image de l'API DeepFake Shield AI : build multi-stage, utilisateur non-root.
# Le modèle (models/champion.onnx + champion.json) n'est pas copié dans l'image :
# il est monté au lancement (voir docker-compose.yml), ce qui permet de changer
# de modèle sans reconstruire l'image.

# ---- Étape 1 : installation des dépendances dans un environnement virtuel ----
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY pyproject.toml .
COPY src ./src
# --no-deps : le package seul, sans PyTorch ni MLflow (inutiles pour servir le modèle)
RUN pip install --no-deps .

# ---- Étape 2 : image d'exécution minimale ----
FROM python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/champion.onnx \
    MODEL_INFO_PATH=/app/models/champion.json

RUN groupadd --system app && useradd --system --gid app --home-dir /app --no-create-home app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
RUN mkdir -p /app/models && chown -R app:app /app

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "deepfake_shield.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
