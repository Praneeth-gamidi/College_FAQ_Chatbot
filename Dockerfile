
FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install the remaining dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install Sentence Transformers
RUN pip install --no-cache-dir sentence-transformers

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
