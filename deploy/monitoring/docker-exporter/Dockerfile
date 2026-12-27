# Per-container CPU / memory / network / health metrics from the Docker API.
FROM python:3.12-slim
RUN pip install --no-cache-dir prometheus-client==0.21.1
WORKDIR /srv
COPY exporter.py .
ENV PYTHONUNBUFFERED=1
EXPOSE 9417
HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9417/metrics', timeout=4)"
CMD ["python", "exporter.py"]
