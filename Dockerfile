FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY app.py .
COPY models/ ./models/
COPY src/ ./src/
COPY data/ ./data/
COPY static/ ./static/

# Create non-root user (UID 1000 for Hugging Face Spaces) and ensure writable data/
RUN useradd -m -u 1000 user \
    && chown -R user:user /app \
    && chmod -R u+rwX /app/data

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
