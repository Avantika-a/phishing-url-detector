"""Build the host-level datasets used for training and testing. Writes data/processed/*.parquet.

phiusiil.parquet   host, reg_domain, y            (y = 1 phishing) from the PhiUSIIL dataset
external.parquet   host, reg_domain, y, source, split
    split = "aug"  extra training data for model v2 (never tested on)
    split = "test" external test data (never trained on)

Leakage rules
- Every external host whose registered domain occurs anywhere in PhiUSIIL is dropped.
- Tranco: a registered domain's popularity rank decides its side. Rank <= 100k -> test, rank > 100k -> aug.
- Phishing.Database: registered domains are randomly split 50/50 into aug and test, so no phishing site
  is on both sides. Phishing hosted on a top-100k registered domain (abused cloud storage, compromised
  sites, URL shorteners) is dropped: a hostname cannot separate it from the legitimate service.
- At most 3 hosts per registered domain in any external set, so a few big platforms cannot dominate.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from urlfeatures import normalise_host, registered_domain  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
RNG = np.random.default_rng(42)
TOP = 100_000
N_TEST, N_AUG = 25_000, 100_000


def _cap_per_domain(df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    return df.sample(frac=1, random_state=1).groupby("reg_domain", sort=False).head(k)


def build_phiusiil() -> pd.DataFrame:
    raw = pd.read_csv(RAW / "PhiUSIIL_Phishing_URL_Dataset.csv", usecols=["URL", "label"])
    df = pd.DataFrame({"host": raw["URL"].map(normalise_host), "y": (raw["label"] == 0).astype(int)})
    df = df[df["host"].str.contains(r"\.", regex=True)]
    conflicts = df.groupby("host")["y"].nunique()
    n_conflict = int((conflicts > 1).sum())
    df = df[~df["host"].isin(conflicts[conflicts > 1].index)].drop_duplicates("host")
    df["reg_domain"] = df["host"].map(registered_domain)
    print(f"PhiUSIIL: {len(raw):,} URLs -> {len(df):,} unique hosts ({n_conflict} hosts with both labels dropped)")
    return df.reset_index(drop=True)


def build_external(phi: pd.DataFrame) -> pd.DataFrame:
    seen_reg = set(phi["reg_domain"])
    # --- legitimate: Tranco (registered domains) and Tranco incl. subdomains (real hostnames)
    t1 = pd.read_csv(RAW / "top-1m.csv", header=None, names=["rank", "host"])
    t2 = pd.read_csv(RAW / "top-1m-incl-subdomains.csv", header=None, names=["rank", "host"])
    tr = pd.concat([t1.assign(kind="domain"), t2.assign(kind="subdomain")])
    tr["host"] = tr["host"].map(normalise_host)
    tr["reg_domain"] = tr["host"].map(registered_domain)
    tr = tr[(tr["kind"] == "domain") | (tr["host"] != tr["reg_domain"])]  # subdomain list: keep real subdomains
    best_rank = tr.groupby("reg_domain")["rank"].min()
    top_reg = set(best_rank[best_rank <= TOP].index)
    tr = tr[~tr["reg_domain"].isin(seen_reg)].drop_duplicates(["host", "kind"])
    tr["side"] = np.where(tr["reg_domain"].isin(top_reg), "test", "aug")

    # --- phishing: Phishing.Database, domains confirmed active
    lines = (RAW / "phishing_domains_active.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
    ph = pd.DataFrame({"host": [normalise_host(l) for l in lines if l.strip() and not l.startswith("#")]})
    ph = ph[ph["host"].str.contains(r"\.", regex=True)].drop_duplicates("host")
    ph["reg_domain"] = ph["host"].map(registered_domain)
    n_before = len(ph)
    ph = ph[~ph["reg_domain"].isin(seen_reg)]
    n_seen = n_before - len(ph)
    abused = ph["reg_domain"].isin(top_reg)
    n_abused = int(abused.sum())
    ph = ph[~abused]
    regs = ph["reg_domain"].unique()
    test_regs = set(RNG.choice(regs, size=len(regs) // 2, replace=False))
    ph["side"] = np.where(ph["reg_domain"].isin(test_regs), "test", "aug")
    print(f"Phishing.Database: {n_before:,} hosts; {n_seen:,} share a domain with PhiUSIIL, "
          f"{n_abused:,} sit on top-100k domains (dropped); {len(ph):,} kept")

    n_tr = len(tr)
    tr = tr[~tr["reg_domain"].isin(set(ph["reg_domain"]))]  # a domain on the phishing list is never "legitimate"
    print(f"Tranco: dropped {n_tr - len(tr):,} entries whose domain is also on the phishing list")
    parts = []
    for side, n in (("test", N_TEST), ("aug", N_AUG)):
        p = _cap_per_domain(ph[ph["side"] == side])
        parts.append(p.sample(min(n, len(p)), random_state=2).assign(y=1, source="phishing_database", split=side))
        for kind in ("domain", "subdomain"):
            t = _cap_per_domain(tr[(tr["side"] == side) & (tr["kind"] == kind)])
            m = n if side == "test" else n // 2
            parts.append(t.sample(min(m, len(t)), random_state=3).assign(y=0, source=f"tranco_{kind}", split=side))
    ext = pd.concat(parts, ignore_index=True)[["host", "reg_domain", "y", "source", "split"]]
    ext = ext.drop_duplicates(["host", "split"])
    assert not set(ext.loc[ext.split == "test", "reg_domain"]) & set(ext.loc[ext.split == "aug", "reg_domain"]) - top_reg
    print(ext.groupby(["split", "source"]).size().to_string())
    return ext


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    phi = build_phiusiil()
    phi.to_parquet(OUT / "phiusiil.parquet", index=False)
    build_external(phi).to_parquet(OUT / "external.parquet", index=False)


if __name__ == "__main__":
    main()
