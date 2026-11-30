# DMS-01 web app: overview, dataset replay and live webcam test (CPU only)
FROM python:3.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY dms01/ dms01/
COPY demo/ demo/
COPY models/ models/
COPY app_server.py .
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8800
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8800/api/health')"
CMD ["python", "-u", "app_server.py", "--host", "0.0.0.0", "--port", "8800", "--max-sessions", "8"]
