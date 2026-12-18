FROM python:3.13-slim
WORKDIR /app
# HOME and HF_HOME point at folders the Hugging Face runtime user can write to
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HOME=/tmp HF_HOME=/app/.cache/huggingface
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
# Download the embedding model at build time, so the first visitor does not wait for it
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')" \
    && chmod -R a+rwX /app/.cache
COPY . .
EXPOSE 8501 8000
# Locally: make all, then docker build -t sentineldesk . && docker run -p 8501:8501 -e GEMINI_API_KEY=... sentineldesk
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
