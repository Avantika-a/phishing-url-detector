"""Scoring used by both the API and the web app: model + known-good allowlist + warning signs."""
from __future__ import annotations

import sys
from pathlib import Path

import torch  # noqa: F401  import before pandas: on Windows the reverse order crashes LightGBM
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import PhishModel  # noqa: E402
from urlfeatures import normalise_host, reasons, registered_domain  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "phish_model.joblib"
ALLOW_PATH = ROOT / "models" / "allowlist_top10k.txt"


class Detector:
    def __init__(self, model_path: Path = MODEL_PATH, allow_path: Path = ALLOW_PATH):
        self.model = PhishModel.load(model_path)
        self.allow = set(allow_path.read_text().split()) if allow_path.exists() else set()

    def score(self, urls: list[str]) -> list[dict]:
        hosts = [normalise_host(u) for u in urls]
        p = self.model.predict_proba(pd.Series(hosts))
        v = self.model.verdict(p)
        out = []
        for u, h, pi, vi in zip(urls, hosts, p, v):
            allowed = registered_domain(h) in self.allow
            out.append({"url": u, "host": h, "registered_domain": registered_domain(h),
                        "verdict": "SAFE" if allowed else str(vi),
                        "phishing_probability": round(float(pi), 4),  # the model's score, before the allowlist
                        "allowlisted": allowed,
                        "warning_signs": [] if allowed else reasons(h)})
        return out
