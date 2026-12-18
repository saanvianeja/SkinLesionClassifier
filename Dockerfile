FROM node:24-slim AS ui
WORKDIR /ui
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY --from=ui /ui/dist web/dist
COPY skinlesion/ skinlesion/
COPY artifacts/ artifacts/
USER 10001
EXPOSE 8501
HEALTHCHECK --start-period=60s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8501/api/health',timeout=5)"
CMD ["python","-m","uvicorn","skinlesion.api:app","--host","0.0.0.0","--port","8501","--no-access-log"]
