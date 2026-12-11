"""REST API for the phishing hostname classifier.

Run:   uvicorn api.main:app --port 8000
Docs:  http://localhost:8000/docs
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from serving import MODEL_PATH, Detector  # noqa: E402  (imports torch before pandas)
from urlfeatures import normalise_host  # noqa: E402

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

app = FastAPI(title="Phishing URL Detector", version="1.0",
              description="Scores the hostname of a URL as SAFE, SUSPICIOUS or PHISHING.")
_det: Detector | None = None


def detector() -> Detector:
    global _det
    if _det is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, "Model not trained yet: run `python src/data.py` and `python src/train.py`.")
        _det = Detector()
    return _det


class URLIn(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048, examples=["http://paypal-account-verify.weebly.com/login"])


class BatchIn(BaseModel):
    urls: list[str] = Field(..., min_length=1, max_length=1000)


def _score(urls: list[str]) -> list[dict]:
    bad = [u for u in urls if "." not in normalise_host(u)]
    if bad:
        raise HTTPException(422, f"Could not find a hostname in: {bad[:3]}")
    return detector().score(urls)


@app.get("/health")
def health() -> dict:
    m = detector().model
    return {"status": "ok", "allowlist_size": len(detector().allow),
            "thresholds": {"safe_below_or_at": m.t_safe, "phishing_at_or_above": m.t_phish}}


@app.post("/predict")
def predict(body: URLIn) -> dict:
    return _score([body.url])[0]


@app.post("/predict/batch")
def predict_batch(body: BatchIn) -> dict:
    res = _score(body.urls)
    return {"n": len(res), "verdict_counts": dict(Counter(r["verdict"] for r in res)), "results": res}
