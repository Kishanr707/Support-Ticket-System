# Packages the FastAPI backend (ML model + API).
# Raw training data (data/) is not included; it is only needed to retrain.

FROM python:3.11-slim

WORKDIR /app

# Dependencies first, so this layer is cached when only code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY alembic.ini .
COPY alembic/ alembic/
COPY src/ src/
COPY models/ models/

EXPOSE 8000

# Run migrations, then start the server. "exec" lets uvicorn receive
# stop signals directly. --host 0.0.0.0 is required inside a container.
# Marks the container healthy/unhealthy in "docker ps". The slim image has
# no curl, so this uses Python's standard library.
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn src.api.main:app --host 0.0.0.0 --port 8000"]