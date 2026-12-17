FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN pip install --no-cache-dir fastapi==0.115.6 uvicorn==0.34.0 pydantic==2.10.4 httpx==0.28.1

COPY schemas /app/schemas
COPY gen/__init__.py /app/gen/__init__.py
COPY gen/common.py /app/gen/common.py
COPY orchestrator /app/orchestrator

EXPOSE 8000
CMD ["uvicorn", "orchestrator.app:app", "--host", "0.0.0.0", "--port", "8000"]
