"""The phishing hostname classifier: three models, a blend, calibration and three verdict bands.

1. LightGBM on 30 hand-crafted lexical features (src/urlfeatures.py) plus the TLD as a category.
2. Logistic regression on character 2-5-gram TF-IDF of the hostname (learns patterns like "-verify-",
   "paypa1", "login-", random-looking strings).
3. A character-level CNN (src/charcnn.py) that learns its own n-gram detectors.
4. The probabilities are blended with weights chosen on validation data (grid over the simplex,
   minimising log-loss), then calibrated with isotonic regression so a score of 0.9 means about 90%
   of such hosts are phishing.
5. Two thresholds, also chosen on validation data, turn the score into SAFE / SUSPICIOUS / PHISHING:
   PHISHING when precision on validation is at least 97%, SAFE when at least 97% of hosts given SAFE
   were legitimate, SUSPICIOUS in between.
"""
from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import torch  # noqa: F401  load before LightGBM: on Windows the reverse order can crash LightGBM's OpenMP
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from urlfeatures import CATEGORICAL, FEATURES, feature_frame, normalise_host  # noqa: E402

TARGET = 0.97  # precision of PHISHING verdicts and legitimate share of SAFE verdicts, on validation
COMPONENTS = ("lexical LightGBM", "char n-gram logistic regression", "char-CNN")

LGB_PARAMS = dict(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  cat_smooth=20, min_data_per_group=50, verbose=-1, random_state=0, n_jobs=-1)


@dataclass
class PhishModel:
    use_cnn: bool = True
    cnn_epochs: int = 4
    weights: tuple = (0.5, 0.5, 0.0)
    t_safe: float = 0.1
    t_phish: float = 0.9
    tld_categories: list = field(default_factory=list)
    lgbm: lgb.LGBMClassifier | None = None
    tfidf: TfidfVectorizer | None = None
    logreg: LogisticRegression | None = None
    cnn: object = None
    calibrator: IsotonicRegression | None = None

    # ---------- features
    def _tab(self, hosts: pd.Series) -> pd.DataFrame:
        X = feature_frame(hosts.reset_index(drop=True))
        X["tld"] = pd.Categorical(X["tld"].astype(str), categories=self.tld_categories)
        return X[FEATURES + CATEGORICAL]

    # ---------- training
    def fit(self, hosts: pd.Series, y: np.ndarray, val_hosts: pd.Series, val_y: np.ndarray) -> dict:
        hosts = hosts.reset_index(drop=True)
        tld = hosts.str.rsplit(".", n=1).str[-1]
        counts = tld.value_counts()
        self.tld_categories = sorted(counts[counts >= 30].index)  # rare TLDs fall back to "unknown"
        self.lgbm = lgb.LGBMClassifier(**LGB_PARAMS).fit(self._tab(hosts), y, categorical_feature=CATEGORICAL)
        self.tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                                     max_features=400_000, dtype=np.float32)
        Xt = self.tfidf.fit_transform("^" + hosts + "$")
        self.logreg = LogisticRegression(C=4.0, solver="liblinear", max_iter=2000).fit(Xt, y)
        if self.use_cnn:
            from charcnn import train_cnn
            self.cnn = train_cnn(hosts, y, val_hosts, val_y, epochs=self.cnn_epochs)

        P = np.column_stack(self.component_proba(val_hosts))
        steps = np.round(np.arange(0, 1.0001, 0.05), 2)
        grid = [(a, b, round(1 - a - b, 2)) for a, b in itertools.product(steps, steps) if a + b <= 1.0001]
        if not self.use_cnn:
            grid = [w for w in grid if w[2] == 0]
        losses = {w: log_loss(val_y, np.clip(P @ np.array(w), 1e-6, 1 - 1e-6)) for w in grid}
        self.weights = tuple(float(x) for x in min(losses, key=losses.get))
        raw = P @ np.array(self.weights)
        self.calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, val_y)
        self._set_thresholds(self.calibrator.predict(raw), val_y)
        return {"blend_weights": dict(zip(COMPONENTS, self.weights)), "t_safe": self.t_safe, "t_phish": self.t_phish}

    def _set_thresholds(self, p: np.ndarray, y: np.ndarray, target: float = TARGET) -> None:
        order = np.argsort(-p)
        ps, ys = p[order], y[order]
        prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)  # precision if we flag the top-k
        ok = np.where(prec >= target)[0]
        self.t_phish = float(ps[ok.max()]) if len(ok) else 1.0
        asc = np.argsort(p)
        pa, ya = p[asc], y[asc]
        npv = np.cumsum(1 - ya) / np.arange(1, len(ya) + 1)  # share legitimate among the k lowest scores
        ok = np.where(npv >= target)[0]
        self.t_safe = float(pa[ok.max()]) if len(ok) else 0.0
        self.t_safe = min(self.t_safe, self.t_phish)

    # ---------- inference
    def component_proba(self, hosts: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hosts = pd.Series(hosts).reset_index(drop=True)
        p_l = self.lgbm.predict_proba(self._tab(hosts))[:, 1]
        p_c = self.logreg.predict_proba(self.tfidf.transform("^" + hosts + "$"))[:, 1]
        if self.cnn is not None:
            from charcnn import predict_cnn
            p_n = predict_cnn(self.cnn, hosts)
        else:
            p_n = np.zeros(len(hosts))
        return p_l, p_c, p_n

    def raw_proba(self, hosts: pd.Series) -> np.ndarray:
        return np.column_stack(self.component_proba(hosts)) @ np.array(self.weights)

    def predict_proba(self, hosts: pd.Series) -> np.ndarray:
        return self.calibrator.predict(self.raw_proba(hosts))

    def verdict(self, p: np.ndarray) -> np.ndarray:
        return np.where(p >= self.t_phish, "PHISHING", np.where(p <= self.t_safe, "SAFE", "SUSPICIOUS"))

    def analyse_url(self, url: str) -> dict:
        host = normalise_host(url)
        p = float(self.predict_proba(pd.Series([host]))[0])
        return {"url": url, "host": host, "phishing_probability": round(p, 4), "verdict": str(self.verdict(np.array([p]))[0])}

    def save(self, path: Path) -> None:
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path) -> "PhishModel":
        return joblib.load(path)
