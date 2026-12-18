"""Deploy the Streamlit console to a Hugging Face Space (Docker SDK).

    pip install -U huggingface_hub
    hf auth login                       # paste a Write token; it is never stored in this repo
    python scripts/deploy_space.py
"""
import os

from dotenv import load_dotenv
from huggingface_hub import HfApi

from sentineldesk.data import ROOT

load_dotenv(ROOT / ".env")
SPACE_ID = os.getenv("HF_SPACE_ID", "Sivapriya21/SentinelDesk")

REQUIRED = ["models/triage_baseline.joblib", "models/kb_kb.faiss", "models/kb_kb_meta.parquet",
            "models/gate.json", "models/calibration.json", "models/voting.json",
            "reports/test_metrics.json", "assets/logo.png"]
missing = [f for f in REQUIRED if not (ROOT / f).exists()]
if missing:
    raise SystemExit(f"Missing {missing}. Run make all first.")

SPACE_README = """---
title: SentinelDesk
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8501
pinned: false
short_description: Multilingual support ticket triage with grounded replies
---
Multilingual (English and German) support ticket triage with tiered, grounded and cited replies.
Code, tests and full evaluation: https://github.com/Sivapriya2123/SentinelDesk
"""

api = HfApi()
api.create_repo(SPACE_ID, repo_type="space", space_sdk="docker", exist_ok=True)
api.upload_folder(
    folder_path=ROOT, repo_id=SPACE_ID, repo_type="space", commit_message="Deploy SentinelDesk",
    allow_patterns=["app.py", "api.py", "Dockerfile", ".dockerignore", "requirements.txt", "pyproject.toml",
                    "sentineldesk/*.py", "assets/*", ".streamlit/config.toml", "reports/test_metrics.json",
                    *[f for f in REQUIRED if f.startswith("models/")]])
api.upload_file(path_or_fileobj=SPACE_README.encode(), path_in_repo="README.md",
                repo_id=SPACE_ID, repo_type="space")

key = os.getenv("GEMINI_API_KEY")
if key:
    api.add_space_secret(SPACE_ID, "GEMINI_API_KEY", key)
else:
    print("No GEMINI_API_KEY in .env: the Space will use REUSE and cited templates only.")
for name in ("GEMINI_MODEL", "GEMINI_FALLBACKS"):
    if os.getenv(name):
        api.add_space_variable(SPACE_ID, name, os.getenv(name))
print(f"Uploaded. Build log and app: https://huggingface.co/spaces/{SPACE_ID}")
