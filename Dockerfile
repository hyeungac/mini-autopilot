FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-demo.txt .
RUN python -m pip install --no-cache-dir -r requirements-demo.txt
COPY src/ ./src/
CMD ["python", "-m", "src.demo"]
