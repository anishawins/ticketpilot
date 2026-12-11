# Small, reproducible image for the API.
# Build AFTER running the pipeline, because the trained models in artifacts/ are copied in.
FROM python:3.12-slim

WORKDIR /app

# CPU-only PyTorch wheel: ~200 MB instead of ~2 GB with CUDA (no GPU on most servers).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Copy requirements FIRST: Docker caches this layer, so code changes don't reinstall packages.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ticketpilot/ ticketpilot/
COPY sql/ sql/
COPY artifacts/ artifacts/
COPY eval/ eval/

EXPOSE 8000
# 0.0.0.0 = listen on all interfaces so the container is reachable from outside.
# Cloud hosts (Render, Railway, HF Spaces) pass the port in $PORT; default 8000 locally.
CMD ["sh", "-c", "uvicorn ticketpilot.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
