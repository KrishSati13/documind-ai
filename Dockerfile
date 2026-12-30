FROM python:3.12-slim

# System dependencies required for OCR (Tesseract) and PDF rendering (poppler)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    poppler-utils \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY app.py .
COPY src/ ./src/
COPY data/sample_docs/ ./data/sample_docs/

# Persist ChromaDB data inside a mountable volume path
RUN mkdir -p /app/data/chroma_db
VOLUME ["/app/data"]

EXPOSE 8501

ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
