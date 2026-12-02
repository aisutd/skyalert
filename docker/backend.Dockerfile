FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY docker/requirements.txt /app/runtime-requirements.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r runtime-requirements.txt && useradd --create-home appuser
COPY backend/ backend/
COPY main.py .
COPY models/ models/
COPY flood/examples/ flood/examples/
COPY flood/truth/ flood/truth/
COPY prototype/ prototype/
RUN mkdir -p /app/data && chown appuser:appuser /app/data
USER appuser
EXPOSE 8000
# Hosts such as Railway pass the port in $PORT; Docker Compose leaves it unset, so 8000.
CMD ["sh", "-c", "exec uvicorn backend.dashboard:app --host 0.0.0.0 --port ${PORT:-8000}"]
