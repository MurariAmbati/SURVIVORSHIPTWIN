# SurvivorshipTwin — Production Dockerfile
# Multi-stage build: build deps → slim runtime image

# ─── Stage 1: Build ─────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build
COPY pyproject.toml README.md ./
COPY survivorship_twin/ survivorship_twin/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --prefix=/install .

# ─── Stage 2: Runtime ───────────────────────────────────────────
FROM python:3.12-slim AS runtime

LABEL maintainer="SurvivorshipTwin Contributors"
LABEL description="Post-treatment cancer digital twin inference service"

# Non-root user for security
RUN groupadd --gid 1000 twin \
    && useradd --uid 1000 --gid twin --create-home twin

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY survivorship_twin/ survivorship_twin/

# Copy default config
COPY config/ config/

# Directories for model checkpoints and logs
RUN mkdir -p /app/checkpoints /app/logs \
    && chown -R twin:twin /app

USER twin

# Default: run the FastAPI prediction service
ENV SURVIVORSHIP_TWIN_DEVICE=cpu
ENV SURVIVORSHIP_TWIN_CHECKPOINT=/app/checkpoints/model.pt
ENV PORT=8000

EXPOSE ${PORT}

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')" || exit 1

ENTRYPOINT ["python", "-m", "uvicorn"]
CMD ["survivorship_twin.api:create_api", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
