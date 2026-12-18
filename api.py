"""SentinelDesk REST API.  Run: uvicorn api:app --port 8000   Docs: http://localhost:8000/docs"""
import json
from functools import lru_cache

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from sentineldesk.data import ROOT

app = FastAPI(title="SentinelDesk", version="0.2.0",
              description="Multilingual support ticket triage with tiered, grounded and cited replies")


class Ticket(BaseModel):
    subject: str = ""
    body: str = Field(..., min_length=1)


@lru_cache(maxsize=1)
def get_pipeline():
    from sentineldesk.pipeline import Pipeline   # heavy import, loaded once on first request
    index = "kb" if (ROOT / "models" / "kb_kb.faiss").exists() else "train"
    return Pipeline(index_split=index)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/triage")
def triage(ticket: Ticket, pipe=Depends(get_pipeline)):
    return pipe.run(ticket.subject, ticket.body)


@app.get("/metrics")
def metrics():
    path = ROOT / "reports" / "test_metrics.json"
    return json.loads(path.read_text()) if path.exists() else {"detail": "Run scripts/evaluate.py first"}
