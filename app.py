"""Streamlit web app: check URLs, and see how the model was evaluated.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch  # noqa: F401  import before pandas: on Windows the reverse order crashes LightGBM
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from domain_age import age_days, rdap_registration  # noqa: E402
from serving import Detector  # noqa: E402
from urlfeatures import normalise_host  # noqa: E402

st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="wide")
COLOURS = {"SAFE": "#2E7D32", "SUSPICIOUS": "#E09F00", "PHISHING": "#C62828"}


@st.cache_resource
def load_detector() -> Detector:
    return Detector()


@st.cache_data(ttl=86400, show_spinner=False)
def cached_registration(domain: str) -> str | None:
    return rdap_registration(domain)


@st.cache_data
def load_json(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text())


if not (ROOT / "models" / "phish_model.joblib").exists():
    st.error("No trained model found. Run `python scripts/download_data.py`, `python src/data.py` and `python src/train.py` first.")
    st.stop()
det = load_detector()
m = det.model
M = load_json("metrics.json")
A = load_json("shortcut_audit.json")

st.title("🛡️ Phishing URL Detector")
st.caption("Scores the hostname of a URL. Trained on 219k PhiUSIIL hosts plus 165k extra hosts, and tested on "
           "fresh phishing domains and popular sites it never saw.")
tab1, tab2, tab3, tab4 = st.tabs(["Check a URL", "Check many URLs", "How well it works", "The dataset shortcut"])

with tab1:
    url = st.text_input("URL", "http://secure-paypal-account-verify.weebly.com/login")
    examples = ["https://www.bbc.co.uk/news", "mail.google.com", "metamask-wallet-restore.pages.dev",
                "https://github.com/login", "http://xn--pple-43d.com", "appleid-verify-icloud-support.com"]
    st.caption("Try: " + " · ".join(f"`{e}`" for e in examples))
    if url.strip():
        host = normalise_host(url)
        if "." not in host:
            st.warning("That does not look like a URL with a hostname.")
        else:
            res = det.score([url])[0]
            p, v = res["phishing_probability"], res["verdict"]
            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown(f"<div style='padding:18px;border-radius:10px;background:{COLOURS[v]};color:white;"
                            f"text-align:center'><div style='font-size:30px;font-weight:700'>{v}</div>"
                            f"<div>model score {p:.1%}</div></div>", unsafe_allow_html=True)
                st.caption(f"Host scored: `{host}`")
                if res["allowlisted"]:
                    st.info(f"`{res['registered_domain']}` is one of the ~10,000 most popular domains (Tranco), "
                            "so it is marked SAFE whatever the model score.")
            with c2:
                fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
                                             gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#333"},
                                                    "steps": [{"range": [0, m.t_safe * 100], "color": "#C8E6C9"},
                                                              {"range": [m.t_safe * 100, m.t_phish * 100], "color": "#FFE9A8"},
                                                              {"range": [m.t_phish * 100, 100], "color": "#FFCDD2"}]}))
                fig.update_layout(height=220, margin=dict(t=20, b=10, l=30, r=30))
                st.plotly_chart(fig, width="stretch")
            r = res["warning_signs"]
            st.subheader("Warning signs found")
            st.write("\n".join(f"- {x}" for x in r) if r else "None of the rule-based warning signs apply. "
                     "The score comes from the model's learned character patterns.")
            reg = res["registered_domain"]
            if not res["allowlisted"] and not reg.replace(".", "").isdigit():
                if st.checkbox(f"Look up when `{reg}` was registered (RDAP, the successor of WHOIS)"):
                    with st.spinner("Asking the domain registry..."):
                        iso = cached_registration(reg)
                    days = age_days(iso)
                    if days is None:
                        st.write(f"No public registration record found for `{reg}` (common for some country domains "
                                 "and for subdomains on hosting platforms).")
                    elif days < 90:
                        st.error(f"⚠️ `{reg}` was registered only **{days:.0f} days ago** ({iso[:10]}). "
                                 "Most phishing domains are weeks old; most legitimate sites are years old.")
                    else:
                        st.success(f"`{reg}` was registered on {iso[:10]}, about **{days / 365:.1f} years ago**.")
                    st.caption("Domain age is shown as extra context and does not change the model score. "
                               "See the README for how much it would add.")
            st.caption(f"Bands: SAFE ≤ {m.t_safe:.3f} < SUSPICIOUS < {m.t_phish:.3f} ≤ PHISHING, chosen so that "
                       "on validation data at least 97% of PHISHING verdicts were phishing and 97% of SAFE verdicts were legitimate.")

with tab2:
    txt = st.text_area("One URL per line", "paypal.com\nlogin-microsoftonline-secure.web.app\namazon.co.uk\n"
                       "dhl-parcel-redelivery-fee.com\ndocs.python.org\nwallet-connect-airdrop-claim.xyz", height=180)
    urls = [u.strip() for u in txt.splitlines() if u.strip()]
    if urls:
        urls = [u for u in urls if "." in normalise_host(u)]
        out = pd.DataFrame(det.score(urls))[["url", "host", "verdict", "phishing_probability", "allowlisted", "warning_signs"]]
        out["warning_signs"] = out["warning_signs"].str.join("; ")
        st.dataframe(out, width="stretch", hide_index=True)
        st.download_button("Download CSV", out.to_csv(index=False), "phishing_scores.csv", "text/csv")

with tab3:
    g = M["phiusiil_grouped_test"]["v2 blend + calibration"]
    e = M["external_test_v2"]
    c = st.columns(4)
    c[0].metric("ROC-AUC, unseen PhiUSIIL sites", f"{g['roc_auc']:.3f}")
    c[1].metric("ROC-AUC, fresh external test", f"{e['all']['roc_auc']:.3f}")
    c[2].metric("Fresh phishing caught (p ≥ 0.5)", f"{e['phishing_database']['recall']:.1%}")
    c[3].metric("Popular sites wrongly flagged", f"{e['tranco_domain']['false_positive_rate']:.1%}")
    rows = []
    for name, key in (("v1: PhiUSIIL only", "external_test_v1"), ("v2: + extra training data", "external_test_v2")):
        r = M[key]
        rows.append({"model": name, "ROC-AUC": r["all"]["roc_auc"], "PR-AUC": r["all"]["pr_auc"],
                     "fresh phishing caught": r["phishing_database"]["recall"],
                     "popular domains flagged": r["tranco_domain"]["false_positive_rate"],
                     "real subdomains flagged": r["tranco_subdomain"]["false_positive_rate"]})
    st.subheader("External test: sites never seen in training")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if (ROOT / "results" / "domain_age_fair.json").exists():
        D = load_json("domain_age_fair.json")
        g = D["auc_gain_from_age"]
        st.subheader("Would domain age help?")
        st.write(f"On {D['n']:,} external-test domains with a registration record (5-fold cross-validated), "
                 f"ROC-AUC goes from {D['models']['model score only']['roc_auc']:.3f} with the model alone to "
                 f"{D['models']['model score + domain age']['roc_auc']:.3f} with registration age added "
                 f"(gain {g['mean']:+.3f}, 95% CI {g['95ci'][0]:+.3f} to {g['95ci'][1]:+.3f}). "
                 f"{D['share_younger_than_1_year']['phishing']:.0%} of phishing domains were under a year old, "
                 f"against {D['share_younger_than_1_year']['legitimate']:.0%} of legitimate ones.")
    for img in ("external_v1_vs_v2.png", "roc_external.png", "calibration.png", "score_bands.png",
                "domain_age.png", "feature_importance.png"):
        if (ROOT / "images" / img).exists():
            st.image(str(ROOT / "images" / img))

with tab4:
    st.write("In PhiUSIIL every legitimate URL is a bare homepage starting with `https://www.`, while phishing "
             "URLs often have paths and plain `http`. A one-line rule therefore looks almost perfect on this "
             "dataset and would be useless in practice. This project scores the hostname only, with the scheme, "
             "`www.` and path removed.")
    st.dataframe(pd.DataFrame([{"method": k, **v} for k, v in {**A["rules"], **A["models_random_split"]}.items()]),
                 width="stretch", hide_index=True)
    if (ROOT / "images" / "shortcut_audit.png").exists():
        st.image(str(ROOT / "images" / "shortcut_audit.png"))
