FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for faiss-cpu
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
# Install CPU-only PyTorch first to save massive RAM/Disk space (prevents CUDA initialization OOM)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Optimize memory usage for Render Free Tier (512MB)
ENV MALLOC_ARENA_MAX=2
ENV OMP_NUM_THREADS=1

# Pre-build indexes at build time to prevent OOM spikes on server startup
RUN python -m scripts.build_index

# Expose port
EXPOSE 8000

# Start server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
