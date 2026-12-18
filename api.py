"""SentinelDesk REST API.  Run: uvicorn api:app --port 8000   Docs: http://localhost:8000/docs"""
import json
import threading
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from sentineldesk.data import ROOT

app = FastAPI(title="SentinelDesk", version="0.3.0",
              description="Multilingual support ticket triage with tiered, grounded and cited replies")
_lock = threading.Lock()   # one ticket at a time keeps the burst window consistent


class Ticket(BaseModel):
    subject: str = ""
    body: str = Field(..., min_length=1)


@lru_cache(maxsize=1)
def _load():
    from sentineldesk.pipeline import Pipeline   # heavy import, loaded once on first request
    index = "kb" if (ROOT / "models" / "kb_kb.faiss").exists() else "train"
    return Pipeline(index_split=index)


def get_pipeline():
    try:
        return _load()
    except Exception as err:   # say what is missing instead of a bare 500
        raise HTTPException(503, f"Models not loaded ({type(err).__name__}: {err}). Run make all first.")


@app.get("/health")
def health():
    loaded = _load.cache_info().currsize > 0
    return {"status": "ok", "models_loaded": loaded}


@app.post("/triage")
def triage(ticket: Ticket, pipe=Depends(get_pipeline)):
    with _lock:
        return pipe.run(ticket.subject, ticket.body)


@app.post("/burst/simulate")
def burst_simulate(pipe=Depends(get_pipeline)):
    with _lock:
        return pipe.simulate_burst()


@app.post("/burst/reset")
def burst_reset(pipe=Depends(get_pipeline)):
    with _lock:
        pipe.reset_burst()
    return {"status": "reset"}


@app.get("/metrics")
def metrics():
    path = ROOT / "reports" / "test_metrics.json"
    return json.loads(path.read_text()) if path.exists() else {"detail": "Run scripts/evaluate.py first"}
