# Multi-stage CPU Dockerfile for VerifyLens (DEP-01 to DEP-05, NFR-SEC-10)
FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-cpu-linux.lock .
RUN pip install --no-cache-dir --require-hashes --prefix=/install -r requirements-cpu-linux.lock

# Pre-download EasyOCR CRAFT + CRNN weights into baked-in model directory (DEP-02)
ENV EASYOCR_MODULE_PATH=/models/easyocr
RUN mkdir -p /models/easyocr && \
    PYTHONPATH=/install/lib/python3.11/site-packages python -c "\
import easyocr; \
easyocr.Reader(['en'], gpu=False, model_storage_directory='/models/easyocr', verbose=False); \
easyocr.Reader(['en', 'hi'], gpu=False, model_storage_directory='/models/easyocr', verbose=False)" && \
    sha256sum /models/easyocr/*.pth > /models/easyocr/SHA256SUMS

FROM python:3.11-slim AS runtime

# Justified runtime OS packages:
# - libglib2.0-0: required by OpenCV headless & PyMuPDF shared libraries
# - libgomp1: OpenMP runtime for PyTorch / EasyOCR CPU inference
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    libzstd1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local
COPY --from=builder /models/easyocr /models/easyocr

WORKDIR /app
COPY app/ /app/app/
COPY run.py /app/run.py

# Non-root appuser with read-only model directory (DEP-04, NFR-SEC-10)
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser && \
    chown -R appuser:appuser /app /models/easyocr

ENV HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    TORCH_HOME=/tmp/.cache/torch \
    VERIFYLENS_MODEL_CACHE_DIR=/models/easyocr \
    VERIFYLENS_OCR_USE_GPU=false \
    VERIFYLENS_ENVIRONMENT=production \
    VERIFYLENS_ENABLE_DEBUG_OUTPUT=false \
    PYTHONUNBUFFERED=1

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
