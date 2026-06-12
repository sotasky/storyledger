FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY storyledger ./storyledger
COPY main.py server.py dashboard.html config.yaml README.md ./

RUN mkdir -p /app/story_storage /app/output /app/.progress /app/logs

EXPOSE 27788

CMD ["python", "server.py", "--host", "0.0.0.0", "--port", "27788", "--progress", ".progress"]
