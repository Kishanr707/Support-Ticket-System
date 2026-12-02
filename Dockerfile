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
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn src.api.main:app --host 0.0.0.0 --port 8000"]