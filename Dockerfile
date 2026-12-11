# Stage 1: Build React + Vite + Tailwind frontend
FROM node:20-slim AS web-builder

WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Stage 2: Python 3.11 slim runtime for FastAPI + PyTorch CPU inference
FROM python:3.11-slim

RUN useradd -m -u 1000 user

WORKDIR /app

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir fastapi uvicorn pydantic numpy scipy

COPY --chown=1000:1000 pyproject.toml SPEC.md ./
COPY --chown=1000:1000 src/ ./src/
RUN pip install --no-cache-dir --no-deps .

COPY --chown=1000:1000 docs/ ./docs/
COPY --chown=1000:1000 demo_assets/ ./demo_assets/
COPY --chown=1000:1000 --from=web-builder /web/dist ./web/dist

USER 1000

ENV HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    HF_HOME=/tmp/.cache/huggingface \
    TORCH_HOME=/tmp/.cache/torch \
    MPLCONFIGDIR=/tmp/.cache/matplotlib \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "uvicorn ghostradar.api.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
