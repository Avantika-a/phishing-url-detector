"""Train and evaluate. Writes results/metrics.json, results/*.parquet and models/phish_model.joblib.

Experiments
1. PhiUSIIL, split by registered domain (test sites never seen in training), against baselines.
2. Model v1 (PhiUSIIL only) on the external test: fresh phishing domains, Tranco top-100k domains and
   real Tranco subdomains, all from sites the model never saw.
3. Model v2 (PhiUSIIL + external "aug" data, disjoint from the test sites) on the same tests.
4. Ablations of v2: each of the three components on its own.
5. Random vs grouped split, with the same two-component pipeline (no CNN, to keep the run short).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import lightgbm as lgb
import torch  # noqa: F401  import before pandas: on Windows the reverse order crashes LightGBM
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import PhishModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, RES, MOD = ROOT / "data/processed", ROOT / "results", ROOT / "models"


def grouped_split(df: pd.DataFrame, frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed).split(df, groups=df["reg_domain"]))
    return df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)


def scores(y: np.ndarray, p: np.ndarray, model: PhishModel | None = None) -> dict:
    out = {"n": int(len(y)), "phishing_share": round(float(y.mean()), 4)}
    if 0 < y.mean() < 1:
        out.update(roc_auc=round(roc_auc_score(y, p), 4), pr_auc=round(average_precision_score(y, p), 4))
    pred = (p >= 0.5).astype(int)
    out.update(accuracy=round(float((pred == y).mean()), 4), brier=round(brier_score_loss(y, p), 4))
    if y.sum():
        out["recall"] = round(recall_score(y, pred), 4)
    if pred.sum() and y.sum():
        out.update(precision=round(precision_score(y, pred), 4), f1=round(f1_score(y, pred), 4))
    if (y == 0).sum():
        out["false_positive_rate"] = round(float(pred[y == 0].mean()), 4)
    if model is not None:
        v = model.verdict(p)
        out["verdicts"] = {k: round(float((v == k).mean()), 4) for k in ("SAFE", "SUSPICIOUS", "PHISHING")}
        if (v == "PHISHING").any():
            out["verdicts"]["precision_of_PHISHING"] = round(float(y[v == "PHISHING"].mean()), 4)
        if (v == "SAFE").any():
            out["verdicts"]["legit_share_of_SAFE"] = round(float(1 - y[v == "SAFE"].mean()), 4)
        if y.sum():
            out["verdicts"]["phishing_caught_as_PHISHING"] = round(float((v[y == 1] == "PHISHING").mean()), 4)
        if (y == 0).sum():
            out["verdicts"]["legit_flagged_as_PHISHING"] = round(float((v[y == 0] == "PHISHING").mean()), 4)
    return out


def external_report(model: PhishModel, ext: pd.DataFrame, p: np.ndarray) -> dict:
    rep = {"all": scores(ext["y"].to_numpy(), p, model)}
    for src, g in ext.groupby("source"):
        rep[src] = scores(g["y"].to_numpy(), p[g.index], model)
    for src in ("tranco_domain", "tranco_subdomain"):  # phishing vs one legitimate source at a time
        m = ext["source"].isin(["phishing_database", src]).to_numpy()
        rep[f"phishing_vs_{src}"] = scores(ext["y"].to_numpy()[m], p[m], model)
    return rep


def main() -> None:
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    MOD.mkdir(exist_ok=True)
    phi = pd.read_parquet(PROC / "phiusiil.parquet")
    ext = pd.read_parquet(PROC / "external.parquet")
    ext_test = ext[ext["split"] == "test"].reset_index(drop=True)
    aug = ext[ext["split"] == "aug"].reset_index(drop=True)
    M: dict = {"data": {"phiusiil_hosts": len(phi), "external_test": ext_test["source"].value_counts().to_dict(),
                        "aug": aug["source"].value_counts().to_dict()}}

    # ---------------- 1. PhiUSIIL, grouped split
    rest, test = grouped_split(phi, 0.2, seed=0)
    train, val = grouped_split(rest, 0.15, seed=1)
    y_te = test["y"].to_numpy()
    M["data"]["phiusiil_split"] = {"train": len(train), "val": len(val), "test": len(test),
                                   "shared_registered_domains_train_test": len(set(train.reg_domain) & set(test.reg_domain))}
    v1 = PhishModel()
    M["v1_fit"] = v1.fit(train["host"], train["y"].to_numpy(), val["host"], val["y"].to_numpy())
    p_v1 = v1.predict_proba(test["host"])
    pl, pc, pn = v1.component_proba(test["host"])
    base = {"majority class (always legitimate)": scores(y_te, np.zeros(len(y_te))),
            "rule: host has a subdomain": scores(y_te, (test["host"].str.count(r"\.") >= 2).astype(float).to_numpy()),}
    tld_tr, tld_te = (d["host"].str.rsplit(".", n=1).str[-1].astype("category") for d in (train, test))
    tld_te = pd.Categorical(tld_te, categories=tld_tr.cat.categories)
    m_tld = lgb.LGBMClassifier(n_estimators=100, verbose=-1).fit(pd.DataFrame({"tld": tld_tr}), train["y"])
    base["TLD only (LightGBM)"] = scores(y_te, m_tld.predict_proba(pd.DataFrame({"tld": tld_te}))[:, 1])
    base["lexical features only (LightGBM)"] = scores(y_te, pl)
    base["character n-grams only (logistic regression)"] = scores(y_te, pc)
    base["character CNN only"] = scores(y_te, pn)
    base["v1 blend + calibration"] = scores(y_te, p_v1, v1)
    M["phiusiil_grouped_test"] = base
    print(f"[{time.time()-t0:.0f}s] v1 done")

    # random vs grouped split with the same 2-component pipeline (no CNN, to keep the run short)
    vg = PhishModel(use_cnn=False)
    vg.fit(train["host"], train["y"].to_numpy(), val["host"], val["y"].to_numpy())
    r_rest, r_test = train_test_split(phi, test_size=0.2, random_state=0, stratify=phi["y"])
    r_train, r_val = train_test_split(r_rest, test_size=0.15, random_state=1, stratify=r_rest["y"])
    vr = PhishModel(use_cnn=False)
    vr.fit(r_train["host"], r_train["y"].to_numpy(), r_val["host"], r_val["y"].to_numpy())
    M["split_comparison_2component"] = {
        "grouped by registered domain": scores(y_te, vg.predict_proba(test["host"])),
        "random": {**scores(r_test["y"].to_numpy(), vr.predict_proba(r_test["host"])),
                   "test_hosts_whose_domain_is_in_train": int(r_test["reg_domain"].isin(set(r_train.reg_domain)).sum())},
    }
    print(f"[{time.time()-t0:.0f}s] split comparison done")

    # ---------------- 2. v1 on the external test
    p_ext_v1 = v1.predict_proba(ext_test["host"])
    M["external_test_v1"] = external_report(v1, ext_test, p_ext_v1)

    # ---------------- 3. v2: add the aug data (its own grouped validation slice)
    aug_tr, aug_val = grouped_split(aug, 0.15, seed=2)
    tr2 = pd.concat([train, aug_tr[["host", "reg_domain", "y"]]], ignore_index=True)
    va2 = pd.concat([val, aug_val[["host", "reg_domain", "y"]]], ignore_index=True)
    v2 = PhishModel()
    M["v2_fit"] = v2.fit(tr2["host"], tr2["y"].to_numpy(), va2["host"], va2["y"].to_numpy())
    p_ext_v2 = v2.predict_proba(ext_test["host"])
    M["external_test_v2"] = external_report(v2, ext_test, p_ext_v2)
    p_v2_phi = v2.predict_proba(test["host"])
    M["phiusiil_grouped_test"]["v2 blend + calibration"] = scores(y_te, p_v2_phi, v2)
    print(f"[{time.time()-t0:.0f}s] v2 done")

    # ---------------- 4. ablations of v2 on the external test (uncalibrated components)
    comps = v2.component_proba(ext_test["host"])
    y_ext = ext_test["y"].to_numpy()
    M["external_test_v2_ablation"] = {
        name: {"roc_auc": round(roc_auc_score(y_ext, c), 4), "pr_auc": round(average_precision_score(y_ext, c), 4)}
        for name, c in zip(("lexical features only (LightGBM)", "character n-grams only (logistic regression)",
                            "character CNN only"), comps)
    }
    M["external_test_v2_ablation"]["blend + calibration"] = {"roc_auc": M["external_test_v2"]["all"]["roc_auc"],
                                                            "pr_auc": M["external_test_v2"]["all"]["pr_auc"]}
    imp = pd.Series(v2.lgbm.booster_.feature_importance("gain"), index=v2.lgbm.booster_.feature_name())
    M["v2_lexical_importance_share"] = (imp / imp.sum()).sort_values(ascending=False).round(4).head(15).to_dict()

    pd.DataFrame({"host": ext_test["host"], "source": ext_test["source"], "y": y_ext,
                  "p_v1": p_ext_v1, "p_v2": p_ext_v2}).to_parquet(RES / "pred_external_test.parquet")
    pd.DataFrame({"host": test["host"], "y": y_te, "p_v1": p_v1, "p_v2": p_v2_phi}).to_parquet(RES / "pred_phiusiil_test.parquet")
    v2.save(MOD / "phish_model.joblib")
    M["runtime_seconds"] = round(time.time() - t0)
    (RES / "metrics.json").write_text(json.dumps(M, indent=2))
    print(json.dumps({k: M[k] for k in ("v1_fit", "v2_fit", "phiusiil_grouped_test", "split_comparison_2component")}, indent=1))
    for k in ("external_test_v1", "external_test_v2"):
        print(k, json.dumps({s: {m: M[k][s].get(m) for m in ("roc_auc", "accuracy", "recall", "false_positive_rate", "verdicts")} for s in M[k]}, indent=1))
    print(json.dumps(M["external_test_v2_ablation"], indent=1))


if __name__ == "__main__":
    main()
