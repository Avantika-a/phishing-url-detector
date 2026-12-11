"""API tests. They need the trained model (models/phish_model.joblib) and are skipped without it."""
import sys
from pathlib import Path

import pytest
import torch  # noqa: F401  before pandas (pulled in by the API): see api/main.py

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytestmark = pytest.mark.skipif(not (ROOT / "models/phish_model.joblib").exists(), reason="model not trained")

from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402

client = TestClient(app)


def test_health_reports_thresholds():
    r = client.get("/health")
    assert r.status_code == 200
    t = r.json()["thresholds"]
    assert 0 <= t["safe_below_or_at"] <= t["phishing_at_or_above"] <= 1


def test_single_prediction_shape():
    r = client.post("/predict", json={"url": "http://secure-paypal-account-verify.weebly.com/login"})
    assert r.status_code == 200
    body = r.json()
    assert body["host"] == "secure-paypal-account-verify.weebly.com"
    assert body["verdict"] in {"SAFE", "SUSPICIOUS", "PHISHING"}
    assert 0 <= body["phishing_probability"] <= 1
    assert body["warning_signs"]


def test_obvious_phishing_scores_higher_than_a_major_site():
    r = client.post("/predict/batch", json={"urls": ["https://www.wikipedia.org", "paypal-login-verify-account.weebly.com"]})
    a, b = r.json()["results"]
    assert b["phishing_probability"] > a["phishing_probability"]


def test_popular_domains_are_allowlisted_but_lookalikes_are_not():
    res = client.post("/predict/batch", json={"urls": ["https://github.com/login", "github-login-verify.weebly.com"]}).json()
    a, b = res["results"]
    assert a["allowlisted"] and a["verdict"] == "SAFE"
    assert not b["allowlisted"] and b["verdict"] == "PHISHING"


def test_rejects_input_without_a_hostname():
    assert client.post("/predict", json={"url": "not a url"}).status_code == 422
