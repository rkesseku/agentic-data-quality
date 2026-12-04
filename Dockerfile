FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CREWAI_DISABLE_TELEMETRY=true \
    CREWAI_TRACING_ENABLED=false \
    OTEL_SDK_DISABLED=true \
    PYDANTIC_AI_NO_BANNER=1 \
    ADQ_MODE=offline \
    ADQ_DEFAULT_FRAMEWORK=rules_baseline

WORKDIR /app

COPY requirements.txt .
RUN grep -vE "^(pytest|ruff)==" requirements.txt > runtime.txt && pip install -r runtime.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps . && useradd --create-home --uid 1000 adq

USER adq
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "agentic_dq.api:app", "--host", "0.0.0.0", "--port", "8000"]
