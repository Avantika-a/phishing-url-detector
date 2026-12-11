"""Does domain age add anything beyond the hostname model?

Registration dates come from RDAP (the successor of WHOIS), asking each registry's own server as
listed in IANA's bootstrap file, at most one request per server every 0.6 s.
Study design:
* Sample registered domains from the EXTERNAL TEST set only (the model never trained on them):
  phishing domains vs legitimate Tranco domains and the parent domains of real Tranco subdomains.
  Hosts on shared hosting (weebly.com, pages.dev, ...) are left out: the age of the platform says
  nothing about the site.
* Look up each registration date (cached; back-off on 429). Lookups that were refused or failed are
  dropped from the analysis, not treated as "no record".
* Compare, with 5-fold cross-validation, logistic regression on
    (a) the model score alone, (b) domain age alone, (c) both, plus a "no age available" flag.
  95% confidence intervals from 1,000 bootstrap resamples of the out-of-fold predictions.

Caveat: legitimate test domains come from the Tranco top 100k, which skews old. Long-tail legitimate
sites are younger, so the gain measured here is an upper bound.

Writes results/domain_age_study.json, results/domain_age_sample.csv and images/domain_age.png.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
REFERENCE_DATE = datetime(2026, 12, 11, tzinfo=timezone.utc)  # date the phishing feed was downloaded


_BOOTSTRAP: dict[str, str] | None = None
_LOCKS: dict[str, threading.Lock] = {}
_LAST: dict[str, float] = {}
MIN_GAP = 0.6  # seconds between requests to the same registry server


def _bootstrap() -> dict[str, str]:
    """IANA's official map from TLD to that registry's RDAP server."""
    global _BOOTSTRAP
    if _BOOTSTRAP is None:
        with urllib.request.urlopen("https://data.iana.org/rdap/dns.json", timeout=30) as r:
            j = json.load(r)
        _BOOTSTRAP = {t: urls[0] for tlds, urls in j["services"] for t in tlds}
    return _BOOTSTRAP


def _throttle(server: str) -> None:
    lock = _LOCKS.setdefault(server, threading.Lock())
    with lock:
        wait = _LAST.get(server, 0) + MIN_GAP - time.time()
        if wait > 0:
            time.sleep(wait)
        _LAST[server] = time.time()


def rdap_lookup(domain: str, timeout: float = 15.0, retries: int = 5) -> tuple[str, str | None]:
    """(status, registration date). status is 'ok', 'not_found', 'no_rdap' (the TLD has no public
    RDAP server, e.g. .de) or 'error' (refused or unreachable: not evidence of anything)."""
    base = _bootstrap().get(domain.rsplit(".", 1)[-1])
    if not base:
        return "no_rdap", None
    server = urllib.parse.urlsplit(base).netloc
    req = urllib.request.Request(base.rstrip("/") + "/domain/" + domain,
                                 headers={"Accept": "application/rdap+json", "User-Agent": "domain-age-research/1.0"})
    for attempt in range(retries):
        _throttle(server)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                j = json.load(r)
            for e in j.get("events", []):
                if e.get("eventAction") == "registration":
                    return "ok", e.get("eventDate")
            return "not_found", None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "not_found", None
            if e.code not in (429, 500, 502, 503, 504):
                return "error", None
            time.sleep(5 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return "error", None


def rdap_registration(domain: str) -> str | None:
    """Registration date (ISO string), or None if unknown."""
    try:
        return rdap_lookup(domain)[1]
    except Exception:
        return None


def age_days(iso: str | None, ref: datetime | None = None) -> float | None:
    if not iso:
        return None
    try:
        d = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return max((ref or datetime.now(timezone.utc)) - d, __import__("datetime").timedelta(0)).total_seconds() / 86400


def main(n_per_class: int = 1000, seed: int = 0) -> None:
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from urlfeatures import SHARED_HOSTING, registered_domain

    d = pd.read_parquet(ROOT / "results/pred_external_test.parquet")
    d["reg_domain"] = d["host"].map(registered_domain)
    platform = d["reg_domain"].map(lambda r: any(r.endswith("." + s) for s in SHARED_HOSTING))
    d = d[~platform & ~d["reg_domain"].str.fullmatch(r"[\d.]+")]
    # one row per registered domain; keep the host's own model score
    d = d.sample(frac=1, random_state=seed).drop_duplicates("reg_domain")
    sample = pd.concat([d[d.y == 1].head(n_per_class), d[d.y == 0].head(n_per_class)], ignore_index=True)

    cache_path = ROOT / "data/processed/rdap_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [r for r in sample["reg_domain"] if cache.get(r, ["error"])[0] == "error"]
    print(f"{len(sample)} domains, {len(todo)} to look up", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, (dom, res) in enumerate(zip(todo, ex.map(rdap_lookup, todo)), 1):
            cache[dom] = list(res)
            if i % 200 == 0:
                cache_path.write_text(json.dumps(cache))
                print(f"  {i}/{len(todo)} looked up ({time.time()-t0:.0f}s)", flush=True)
    cache_path.write_text(json.dumps(cache))

    sample["rdap_status"] = sample["reg_domain"].map(lambda r: cache[r][0])
    sample["registered"] = sample["reg_domain"].map(lambda r: cache[r][1])
    status_counts = {str(k): {str(s): int(n) for s, n in v.items()}
                     for k, v in sample.groupby("y")["rdap_status"].value_counts().unstack(fill_value=0).iterrows()}
    sample = sample[sample["rdap_status"] != "error"].reset_index(drop=True)  # refused lookups say nothing
    sample["age_days"] = sample["registered"].map(lambda s: age_days(s, REFERENCE_DATE))
    sample[["reg_domain", "source", "y", "rdap_status", "registered", "age_days", "p_v2"]].to_csv(
        ROOT / "results/domain_age_sample.csv", index=False)

    has = sample["age_days"].notna()
    y = sample["y"].to_numpy()
    logit = np.log(np.clip(sample["p_v2"], 1e-4, 1 - 1e-4) / (1 - np.clip(sample["p_v2"], 1e-4, 1 - 1e-4)))
    log_age = np.log1p(sample["age_days"].fillna(0))
    X = {"model score only": np.column_stack([logit]),
         "domain age only": np.column_stack([log_age, ~has]),
         "model score + domain age": np.column_stack([logit, log_age, ~has])}
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = {k: cross_val_predict(LogisticRegression(max_iter=1000), x, y, cv=cv, method="predict_proba")[:, 1] for k, x in X.items()}

    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(1000)]

    def ci(f):
        vals = [f(b) for b in boots]
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    def fpr_at_recall(p, target=0.8):
        thr = np.quantile(p[y == 1], 1 - target)
        return float((p[y == 0] >= thr).mean())

    res = {"lookup_status_by_label (1=phishing)": status_counts,
           "n": int(len(y)), "phishing": int(y.sum()), "legitimate": int((1 - y).sum()),
           "rdap_coverage": {"phishing": round(float(has[y == 1].mean()), 4), "legitimate": round(float(has[y == 0].mean()), 4)},
           "median_age_days": {"phishing": float(sample.loc[(y == 1) & has, "age_days"].median()),
                               "legitimate": float(sample.loc[(y == 0) & has, "age_days"].median())},
           "share_registered_last_90_days": {
               "phishing": round(float((sample.loc[y == 1, "age_days"] < 90).sum() / has[y == 1].sum()), 4),
               "legitimate": round(float((sample.loc[y == 0, "age_days"] < 90).sum() / has[y == 0].sum()), 4)},
           "models": {}}
    for k, p in oof.items():
        res["models"][k] = {"roc_auc": round(float(roc_auc_score(y, p)), 4),
                            "roc_auc_95ci": ci(lambda b, p=p: roc_auc_score(y[b], p[b])),
                            "false_positive_rate_at_80pct_recall": round(fpr_at_recall(p), 4)}
    a, b = oof["model score + domain age"], oof["model score only"]
    res["auc_gain_from_age"] = {"mean": round(float(roc_auc_score(y, a) - roc_auc_score(y, b)), 4),
                                "95ci": ci(lambda i: roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))}
    (ROOT / "results/domain_age_study.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    plot(sample)


def plot(sample) -> None:
    import numpy as np
    from viz_style import SERIES, finish, plt

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bins = np.logspace(0, np.log10(15000), 40)
    for y, name, c in ((0, "Legitimate", SERIES[0]), (1, "Phishing", SERIES[1])):
        a = sample.loc[(sample.y == y) & sample.age_days.notna(), "age_days"].clip(lower=1)
        ax.hist(a, bins=bins, color=c, alpha=0.75, label=f"{name} (median {a.median() / 365.25:.1f} years)",
                weights=np.full(len(a), 100 / len(a)))
    ax.set_xscale("log")
    ax.set_xticks([1, 7, 30, 365, 3650], ["1 day", "1 week", "1 month", "1 year", "10 years"])
    ax.set_xlabel("Domain age on 11 Dec 2026 (log scale)")
    ax.set_ylabel("% of domains")
    ax.legend(loc="upper center")
    ax.set_title("Age of phishing vs legitimate domains in the external test")
    finish(fig, ROOT / "images/domain_age.png",
           "Domains with a registration record (RDAP). Legitimate ones are Tranco top-100k sites, which skew old.")


if __name__ == "__main__":
    main()
