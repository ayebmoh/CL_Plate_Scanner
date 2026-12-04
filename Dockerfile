FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PLATE_FEEDBACK_DB=/data/plate_feedback.sqlite3 \
    HF_HOME=/data/.cache/huggingface \
    XDG_CACHE_HOME=/data/.cache

WORKDIR /app/backend
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/main.py backend/detector.py backend/feedback_store.py backend/model_registry.py backend/image_processing.py backend/ocr.py ./
COPY backend/models/ ./models/
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /data /data/.cache/huggingface \
    && chown -R app:app /data /home/app

USER app
EXPOSE 8000
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
