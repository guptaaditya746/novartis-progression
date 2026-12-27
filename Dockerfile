FROM python:3.12-slim

# XGBoost needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]"

# The model is mounted at run time, never baked in: it was trained on restricted data.
ENV NOVARTIS_MODEL=/models/model.joblib OMP_NUM_THREADS=2
RUN useradd --no-create-home app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=20s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "novartis.api:app", "--host", "0.0.0.0", "--port", "8000"]
