"""How much of PhiUSIIL's near-perfect accuracy comes from how the data was collected?

Runs simple rules and models on the dataset exactly as published and writes results/shortcut_audit.json.
PhiUSIIL labels: 1 = legitimate, 0 = phishing. Here y = 1 means phishing.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    df = pd.read_csv(ROOT / "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv")
    y = (df["label"] == 0).astype(int).to_numpy()
    url = df["URL"].str.lower()
    after_scheme = url.str.replace(r"^[a-z]+://", "", regex=True)
    has_path = after_scheme.str.contains(r"/.", regex=True)
    out = {"rows": int(len(df)), "phishing_share": float(y.mean())}

    rules = {
        "URL has a path": has_path,
        "URL does not start with https://www.": ~url.str.startswith("https://www."),
        "has a path OR does not start with https://www.": has_path | ~url.str.startswith("https://www."),
    }
    out["rules"] = {
        name: {
            "accuracy": round(accuracy_score(y, pred.astype(int)), 4),
            "share_of_phishing_caught": round(float(pred[y == 1].mean()), 4),
            "share_of_legit_flagged": round(float(pred[y == 0].mean()), 4),
        }
        for name, pred in rules.items()
    }

    feats = [c for c in df.columns if c not in ("FILENAME", "URL", "Domain", "TLD", "Title", "label")]
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0, stratify=y)
    models = {}
    for name, cols in {
        "all 50 published features (URL + page content)": feats,
        "URLSimilarityIndex alone": ["URLSimilarityIndex"],
        "LineOfCode alone (page size)": ["LineOfCode"],
        "IsHTTPS alone": ["IsHTTPS"],
    }.items():
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=31, verbose=-1, random_state=0)
        m.fit(df.iloc[tr][cols], y[tr])
        p = m.predict_proba(df.iloc[te][cols])[:, 1]
        models[name] = {"accuracy": round(accuracy_score(y[te], p >= 0.5), 4), "roc_auc": round(roc_auc_score(y[te], p), 4)}
    out["models_random_split"] = models
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/shortcut_audit.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
