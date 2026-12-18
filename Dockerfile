FROM python:3.13-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY . .
EXPOSE 8501 8000
# The models/ folder must exist (run "make all" first). Pass the key at run time:
# docker run -p 8501:8501 -e GEMINI_API_KEY=... sentineldesk
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
