FROM python:3.12-slim

WORKDIR /app

# Install dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir ".[api]"

# Copy source
COPY . .

EXPOSE 8000

ENTRYPOINT ["python", "main.py"]
CMD ["--file", "data/sample.log", "--batch", "--api"]
