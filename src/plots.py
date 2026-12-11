"""Charts for the README and the app. Reads results/, writes images/."""
import json
import sys
from pathlib import Path

import torch  # noqa: F401  import before pandas: on Windows the reverse order crashes LightGBM
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from viz_style import INK_2, MUTED, SERIES, finish, plt  # noqa: E402
from model import PhishModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, IMG = ROOT / "results", ROOT / "images"
IMG.mkdir(exist_ok=True)
M = json.loads((RES / "metrics.json").read_text())
A = json.loads((RES / "shortcut_audit.json").read_text())


def shortcut_audit():
    items = [("Always 'legitimate'", 1 - A["phishing_share"]),
             ("URL has a path", A["rules"]["URL has a path"]["accuracy"]),
             ("Doesn't start https://www.", A["rules"]["URL does not start with https://www."]["accuracy"]),
             ("Path OR no https://www.", A["rules"]["has a path OR does not start with https://www."]["accuracy"]),
             ("All 50 published features", A["models_random_split"]["all 50 published features (URL + page content)"]["accuracy"])]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = np.arange(len(items))[::-1]
    cols = [MUTED, MUTED, SERIES[1], SERIES[1], SERIES[1]]
    ax.barh(y, [v * 100 for _, v in items], color=cols, height=0.6)
    for yi, (_, v) in zip(y, items):
        ax.text(v * 100 + 0.5, yi, f"{v:.1%}", va="center", fontsize=9)
    ax.set_yticks(y, [n for n, _ in items])
    ax.set_xlim(50, 104)
    ax.set_xlabel("Accuracy on PhiUSIIL as published (%)")
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_title("Simple rules about URL format score almost perfectly on PhiUSIIL")
    finish(fig, IMG / "shortcut_audit.png", "Rules use only the scheme, 'www.' and path, which reflect how the data was collected, not phishing.")


def external_v1_vs_v2():
    v1, v2 = M["external_test_v1"], M["external_test_v2"]
    labels = ["Fresh phishing\ncaught", "Popular domains\nflagged", "Real subdomains\nflagged"]
    a = [v1["phishing_database"]["recall"], v1["tranco_domain"]["false_positive_rate"], v1["tranco_subdomain"]["false_positive_rate"]]
    b = [v2["phishing_database"]["recall"], v2["tranco_domain"]["false_positive_rate"], v2["tranco_subdomain"]["false_positive_rate"]]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(x - 0.19, np.array(a) * 100, 0.36, color=SERIES[0], label="v1: PhiUSIIL only")
    ax.bar(x + 0.19, np.array(b) * 100, 0.36, color=SERIES[1], label="v2: + extra training data")
    for xi, (p, q) in enumerate(zip(a, b)):
        ax.text(xi - 0.19, p * 100 + 1.5, f"{p:.1%}", ha="center", fontsize=8.5)
        ax.text(xi + 0.19, q * 100 + 1.5, f"{q:.1%}", ha="center", fontsize=8.5)
    ax.set_xticks(x, labels)
    ax.set_ylabel("% of hosts (score ≥ 0.5)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper center", ncol=1)
    ax.set_title("External test on sites never seen in training")
    finish(fig, IMG / "external_v1_vs_v2.png", "25k fresh phishing domains (Phishing.Database), 25k Tranco top-100k domains, 25k real Tranco subdomains.")


def roc_external():
    d = pd.read_parquet(RES / "pred_external_test.parquet")
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for col, name, c in (("p_v1", "v1", SERIES[0]), ("p_v2", "v2", SERIES[1])):
        fpr, tpr, _ = roc_curve(d["y"], d[col])
        key = "external_test_v1" if col == "p_v1" else "external_test_v2"
        ax.plot(fpr, tpr, color=c, label=f"{name}  (AUC {M[key]['all']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.grid(axis="both")
    ax.legend(loc="lower right")
    ax.set_title("ROC, external test")
    finish(fig, IMG / "roc_external.png")


def calibration():
    d = pd.read_parquet(RES / "pred_external_test.parquet")
    p2 = pd.read_parquet(RES / "pred_phiusiil_test.parquet")
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    for frame, col, name, c in ((p2, "p_v2", "PhiUSIIL unseen sites", SERIES[0]), (d, "p_v2", "External test", SERIES[1])):
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(frame[col], bins) - 1, 0, 9)
        g = frame.groupby(idx).agg(p=(col, "mean"), y=("y", "mean"), n=("y", "size"))
        g = g[g["n"] >= 50]
        ax.plot(g["p"], g["y"], marker="o", ms=5, color=c, label=name)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="perfect calibration")
    ax.set_xlabel("Predicted phishing probability"); ax.set_ylabel("Observed share phishing")
    ax.grid(axis="both")
    ax.legend(loc="upper left")
    ax.set_title("Calibration of model v2")
    finish(fig, IMG / "calibration.png", "Bins with at least 50 hosts.")


def score_bands():
    m = PhishModel.load(ROOT / "models/phish_model.joblib")
    d = pd.read_parquet(RES / "pred_external_test.parquet")
    names = {"phishing_database": "Fresh phishing", "tranco_domain": "Popular domains", "tranco_subdomain": "Real subdomains"}
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    y = np.arange(3)[::-1]
    for yi, (src, nm) in zip(y, names.items()):
        v = m.verdict(d.loc[d["source"] == src, "p_v2"].to_numpy())
        left = 0
        for band, col in (("SAFE", SERIES[2]), ("SUSPICIOUS", SERIES[3]), ("PHISHING", SERIES[7])):
            share = (v == band).mean() * 100
            ax.barh(yi, share, left=left, color=col, height=0.6, edgecolor="white", linewidth=2,
                    label=band if yi == y[0] else None)
            if share >= 6:
                ax.text(left + share / 2, yi, f"{share:.0f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
            left += share
    ax.set_yticks(y, list(names.values()))
    ax.set_xlim(0, 100); ax.set_xlabel("% of hosts")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.set_title("Verdicts of model v2 on the external test")
    finish(fig, IMG / "score_bands.png")


def feature_importance():
    s = pd.Series(M["v2_lexical_importance_share"]).head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh(s.index, s.values * 100, color=SERIES[0], height=0.6)
    ax.set_xlabel("Share of total split gain (%)")
    ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_title("What the LightGBM part of v2 relies on")
    finish(fig, IMG / "feature_importance.png", "Top 12 of 31 inputs; the n-gram and CNN components are not shown.")


def model_comparison():
    g = M["phiusiil_grouped_test"]
    e = M["external_test_v2_ablation"]
    names = ["rule: host has a subdomain", "TLD only (LightGBM)", "lexical features only (LightGBM)",
             "character n-grams only (logistic regression)", "character CNN only", "v1 blend + calibration"]
    short = ["Rule: has subdomain", "TLD only", "Lexical LightGBM", "Char n-gram LogReg", "Char-CNN", "Blend + calibration"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    y = np.arange(len(names))[::-1]
    vals = [g[n]["roc_auc"] for n in names]
    cols = [MUTED, MUTED, SERIES[0], SERIES[0], SERIES[0], SERIES[1]]
    axes[0].barh(y, vals, color=cols, height=0.6)
    for yi, v in zip(y, vals):
        axes[0].text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=8.5)
    axes[0].set_yticks(y, short)
    axes[0].set_xlim(0.5, 1.02)
    axes[0].set_title("Unseen PhiUSIIL sites (v1)", fontsize=10.5)
    ext_names = ["lexical features only (LightGBM)", "character n-grams only (logistic regression)",
                 "character CNN only", "blend + calibration"]
    ev = [e[n]["roc_auc"] for n in ext_names]
    ye = y[2:]
    axes[1].barh(ye, ev, color=[SERIES[0]] * 3 + [SERIES[1]], height=0.6)
    for yi, v in zip(ye, ev):
        axes[1].text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=8.5)
    axes[1].set_xlim(0.5, 1.02)
    axes[1].set_title("External test (v2)", fontsize=10.5)
    for ax in axes:
        ax.set_xlabel("ROC-AUC")
        ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    fig.suptitle("Each component and baseline, ROC-AUC", x=0.01, ha="left", fontweight="bold", fontsize=12)
    finish(fig, IMG / "model_comparison.png")


if __name__ == "__main__":
    for f in (shortcut_audit, model_comparison, external_v1_vs_v2, roc_external, calibration, score_bands, feature_importance):
        f()
        print("ok", f.__name__)
