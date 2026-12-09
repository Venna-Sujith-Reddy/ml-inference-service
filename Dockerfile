# syntax=docker/dockerfile:1.7
# ---- builder: resolve and install dependencies into an isolated prefix -------------------------
FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt

# ---- runtime: small image, no compilers, non-root ----------------------------------------------
FROM python:3.11-slim AS runtime
# One BLAS/OpenMP thread per worker avoids thread oversubscription on small CPU-quota containers.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MODEL_DIR=/app/artifacts \
    WEB_CONCURRENCY=1

RUN groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --no-create-home app
WORKDIR /app
COPY --from=builder /install /usr/local
COPY app ./app
COPY artifacts ./artifacts
USER app
EXPOSE 8000

# Liveness for plain `docker run`; ECS/ALB use /readyz via their own health checks.
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status == 200 else 1)"

# exec form so SIGTERM reaches uvicorn (graceful shutdown during ECS deploys)
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--log-level", "warning", "--no-access-log"]
