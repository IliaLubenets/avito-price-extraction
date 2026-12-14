FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt

COPY solution.py config.py parser.py features.py patterns.py metrics.py check.py ./
CMD ["python", "solution.py", "all", "--data", "/data", "--model", "/output/classifier.joblib", "--output", "/output/answer.csv"]
