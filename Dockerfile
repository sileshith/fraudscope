FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
WORKDIR /app
COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.lock
COPY fraudscope ./fraudscope
COPY configs/config.yaml ./configs/config.yaml
ENV FRAUDSCOPE_CONFIG=/app/configs/config.yaml
RUN pip install --no-cache-dir --no-deps . \
 && python -m fraudscope.cli demo --seeds 42 --out /tmp/fraudscope-demo \
 && mkdir -p /app/models \
 && cp /tmp/fraudscope-demo/seed_42/model.joblib /tmp/fraudscope-demo/seed_42/model.json /app/models/ \
 && rm -rf /tmp/fraudscope-demo \
 && useradd --uid 10001 --create-home appuser \
 && mkdir /app/runtime && chown appuser:appuser /app/runtime
USER 10001
ENV FRAUDSCOPE_MODEL=/app/models/model.joblib FRAUDSCOPE_DB=/app/runtime/fraudscope.sqlite
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/healthz',timeout=2)"
CMD ["python","-m","uvicorn","fraudscope.service:create_app","--factory","--host","0.0.0.0","--port","8000","--workers","1"]
