# Video AI Service Dockerfile
# Lightweight Python image for AI-only service (no Playwright/FFmpeg)

FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install uv for fast dependency management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Copy dependency files
COPY pyproject.toml ./

# Install dependencies (no frozen lock for fresh install)
RUN uv sync --no-dev

# Copy source code
COPY src ./src

# Create non-root user
RUN groupadd -r neatix && useradd -r -g neatix neatix
RUN chown -R neatix:neatix /app

# Set environment
ENV VIDEO_AI_HOST=0.0.0.0 \
    VIDEO_AI_PORT=8002 \
    VIDEO_AI_NODE_ENV=production

# Expose port
EXPOSE 8002

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8002/health')"

# Run as non-root user
USER neatix

# Start server
CMD ["uv", "run", "video-ai"]
