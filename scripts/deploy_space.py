"""Upload the app and models to a Hugging Face Space, and set the API key as a secret."""
import os

from dotenv import load_dotenv
from huggingface_hub import HfApi

from sentineldesk.data import ROOT

load_dotenv()
SPACE_ID = os.getenv("HF_SPACE_ID")   # e.g. your-hf-username/SentinelDesk
SPACE_README = """---
title: SentinelDesk
emoji: 🛡️
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
---
Multilingual incident triage with grounded, cited replies. Code: https://github.com/Sivapriya2123/SentinelDesk
"""

api = HfApi()
api.create_repo(SPACE_ID, repo_type="space", space_sdk="docker", exist_ok=True)
api.upload_folder(
    folder_path=ROOT, repo_id=SPACE_ID, repo_type="space",
    allow_patterns=["app.py", "Dockerfile", "requirements.txt", "sentineldesk/*.py",
                    "models/triage_baseline.joblib", "models/kb_kb.faiss",
                    "models/kb_kb_meta.parquet", "models/gate.json", "reports/*.json"])
api.upload_file(path_or_fileobj=SPACE_README.encode(), path_in_repo="README.md",
                repo_id=SPACE_ID, repo_type="space")
api.add_space_secret(SPACE_ID, "GEMINI_API_KEY", os.environ["GEMINI_API_KEY"])
api.add_space_variable(SPACE_ID, "GEMINI_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
print(f"Deployed: https://huggingface.co/spaces/{SPACE_ID}")