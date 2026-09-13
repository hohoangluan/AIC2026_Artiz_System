FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --uid 10001 --no-create-home appuser
COPY indexdb/ indexdb/
COPY api/ api/
COPY tests/ tests/
COPY pytest.ini .
USER appuser
EXPOSE 8000
CMD ["python", "-m", "indexdb.init_stores"]
