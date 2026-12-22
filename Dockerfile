FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[serve,dashboard]"

COPY config ./config
COPY scripts ./scripts
COPY dashboard ./dashboard

EXPOSE 8000 8501

CMD ["uvicorn", "fraudguard.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
