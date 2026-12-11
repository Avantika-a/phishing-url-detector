"""Known-good allowlist used when serving, and its effect on the external test.

Production phishing filters do not score google.com from scratch: they keep a list of very popular
domains. Here that is the Tranco top 10,000 registered domains, minus any that appear in the
phishing feeds. Hosts on shared hosting (weebly.com, pages.dev, ...) count as their own registered
domain, so `anything.weebly.com` is never allowlisted.

The model-only metrics in results/metrics.json do NOT use this list. This script writes
models/allowlist_top10k.txt and results/deployed_metrics.json, which shows the external test with the
list applied. Caveat: the list comes from the same Tranco ranking as the legitimate test hosts, so
the 'deployed' false-positive rates are optimistic for the top 10k and the model-only rates are the
honest estimate for less popular sites.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from urlfeatures import registered_domain  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOP_N = 10_000


def build() -> set[str]:
    tr = pd.read_csv(ROOT / "data/raw/top-1m.csv", header=None, names=["rank", "domain"], nrows=TOP_N)
    # drop a domain only if Phishing.Database lists the bare domain itself (a phishing page on
    # sites.google.com should not take google.com off the list). PhiUSIIL is not used here: it labels
    # whole URLs, so e.g. a phishing redirect path on google.com reduces to the bare host google.com.
    ph = pd.read_parquet(ROOT / "data/processed/external.parquet").query("y == 1")[["host", "reg_domain"]]
    phish = set(ph.loc[ph["host"] == ph["reg_domain"], "reg_domain"])
    allow = {registered_domain(d) for d in tr["domain"].astype(str)}
    allow = {d for d in allow if d and d not in phish and d == d.lower()}
    (ROOT / "models/allowlist_top10k.txt").write_text("\n".join(sorted(allow)) + "\n")
    return allow


def deployed_metrics(allow: set[str]) -> dict:
    from model import PhishModel
    m = PhishModel.load(ROOT / "models/phish_model.joblib")
    d = pd.read_parquet(ROOT / "results/pred_external_test.parquet")
    hit = d["host"].map(registered_domain).isin(allow)
    v = pd.Series(m.verdict(d["p_v2"].to_numpy()), index=d.index).where(~hit, "SAFE")
    flagged = d["p_v2"].where(~hit, 0.0) >= 0.5
    out = {"allowlist_size": len(allow)}
    for src, g in d.groupby("source"):
        out[src] = {"n": len(g), "allowlisted_share": round(float(hit[g.index].mean()), 4),
                    "flagged_p_ge_0.5": round(float(flagged[g.index].mean()), 4),
                    "verdict_PHISHING": round(float((v[g.index] == "PHISHING").mean()), 4),
                    "verdict_SAFE": round(float((v[g.index] == "SAFE").mean()), 4)}
    return out


if __name__ == "__main__":
    allow = build()
    res = deployed_metrics(allow)
    (ROOT / "results/deployed_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
