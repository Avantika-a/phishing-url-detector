"""Fair version of the domain-age comparison: only domains with an actual registration date.

In the main study, 55% of phishing domains returned "not found": they were deleted or taken down after
the feed listed them. "No record" is then mostly a sign of a past takedown, which is not known while an
attack is live. Here both classes are restricted to domains whose registration date was found, so the
comparison measures age itself. Writes results/domain_age_fair.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
s = pd.read_csv(ROOT / "results/domain_age_sample.csv")
s = s[s["rdap_status"] == "ok"].dropna(subset=["age_days"]).reset_index(drop=True)
y = s["y"].to_numpy()
p = np.clip(s["p_v2"], 1e-4, 1 - 1e-4)
logit = np.log(p / (1 - p))
log_age = np.log1p(s["age_days"])
X = {"model score only": np.column_stack([logit]), "domain age only": np.column_stack([log_age]),
     "model score + domain age": np.column_stack([logit, log_age])}
cv = StratifiedKFold(5, shuffle=True, random_state=0)
oof = {k: cross_val_predict(LogisticRegression(max_iter=1000), x, y, cv=cv, method="predict_proba")[:, 1] for k, x in X.items()}
rng = np.random.default_rng(0)
boots = [rng.integers(0, len(y), len(y)) for _ in range(1000)]


def ci(f):
    v = [f(b) for b in boots]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


res = {"n": int(len(y)), "phishing": int(y.sum()), "legitimate": int((1 - y).sum()),
       "median_age_years": {"phishing": round(float(s.loc[y == 1, "age_days"].median()) / 365.25, 1),
                            "legitimate": round(float(s.loc[y == 0, "age_days"].median()) / 365.25, 1)},
       "share_younger_than_1_year": {"phishing": round(float((s.loc[y == 1, "age_days"] < 365).mean()), 4),
                                     "legitimate": round(float((s.loc[y == 0, "age_days"] < 365).mean()), 4)},
       "models": {k: {"roc_auc": round(float(roc_auc_score(y, v)), 4),
                      "roc_auc_95ci": ci(lambda b, v=v: roc_auc_score(y[b], v[b]))} for k, v in oof.items()}}
a, b = oof["model score + domain age"], oof["model score only"]
res["auc_gain_from_age"] = {"mean": round(float(roc_auc_score(y, a) - roc_auc_score(y, b)), 4),
                            "95ci": ci(lambda i: roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))}
(ROOT / "results/domain_age_fair.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
