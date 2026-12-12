FROM node:24-slim AS web
WORKDIR /web
COPY web/package*.json ./
RUN npm install
COPY web ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt
RUN useradd --uid 1000 app && mkdir -p /app/runs /app/docs /cache && chown app:app /app/runs /app/docs /cache
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 JAX_COMPILATION_CACHE_DIR=/cache
COPY tinyearth tinyearth
COPY tests tests
COPY --from=web /web/dist /app/static
USER app
HEALTHCHECK --interval=15s --timeout=5s --start-period=180s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "tinyearth.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
