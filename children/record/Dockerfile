# Child 3 (Record) - offline CPU container
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.6.0" && \
    pip install --no-cache-dir fastapi==0.115.6 uvicorn==0.34.0 pydantic==2.10.4 \
    "transformers>=4.51.0" sentencepiece==0.2.0 protobuf==5.29.3

COPY schemas /app/schemas
COPY gen/__init__.py /app/gen/__init__.py
COPY gen/common.py /app/gen/common.py
COPY children/record/app.py /app/app.py

EXPOSE 8003
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8003"]
