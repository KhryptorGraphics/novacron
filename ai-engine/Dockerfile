# AI Operations Engine Dockerfile
# Python 3.13: requirements.txt cannot be satisfied on 3.12, where
# alibi-detect is selected and needs numpy<2 while the core set needs >=2.1.
FROM python:3.13-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # numba/stumpy CUDA init segfaults at import on GPU-less aarch64
    # (novacron-gwh); override to 0 only with a working CUDA toolkit.
    NUMBA_DISABLE_CUDA=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libpq-dev \
    libhdf5-dev \
    pkg-config \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user. The uid/gid are pinned to 1000 because the compose
# files run this image as user "1000:1000" and the model/log directories
# below must be writable by that uid.
RUN groupadd -r -g 1000 aiengine && useradd -r -u 1000 -g aiengine aiengine

# Set working directory
WORKDIR /app

# Install Python dependencies from the hashed lock of requirements.txt
# (core, ml and dev sets), wheels only, so no package runs build scripts.
COPY requirements.lock ./
RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r requirements.lock

# Copy application code. The package is imported from /app rather than
# installed, so building it (and fetching its build backend) is not needed.
COPY ai_engine/ ./ai_engine/
ENV PYTHONPATH=/app

# Create directories for models and logs
RUN mkdir -p /var/lib/novacron/ai-models /var/log/novacron-ai && \
    chown -R aiengine:aiengine /var/lib/novacron /var/log/novacron-ai

# Switch to non-root user
USER aiengine

# Liveness: /health answers 200 while the server runs, also before any model
# is trained (status "degraded"). Use /ready to gate traffic on predictions.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${AI_ENGINE_PORT:-8093}/health" || exit 1

EXPOSE 8093

# Binds AI_ENGINE_HOST:AI_ENGINE_PORT, 127.0.0.1:8093 by default. To serve
# other containers set AI_ENGINE_HOST=0.0.0.0 and SECURITY_API_KEY (without a
# key /api/* answers loopback callers only).
CMD ["python", "-m", "ai_engine.api.main"]