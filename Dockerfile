FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 KA_CONTAINER=1 ANONYMIZED_TELEMETRY=False
WORKDIR /opt/knowledge
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
COPY src ./src
COPY launch.py workspace.py ./
RUN useradd --create-home --uid 10001 knowledge && mkdir -p data && chown knowledge:knowledge data
USER knowledge
EXPOSE 8503
HEALTHCHECK --interval=20s --start-period=90s --timeout=8s CMD ["python","-c","import urllib.request as u; u.urlopen('http://127.0.0.1:8503/_stcore/health', timeout=3); u.urlopen(u.Request('http://127.0.0.1:8765/api/health',headers={'X-KA-Client':'workspace'}), timeout=3)"]
CMD ["python","-B","launch.py","--container"]
