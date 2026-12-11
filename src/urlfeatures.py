"""Turn a raw URL into a normalised hostname and 30 lexical features.

The model works on the hostname only. In the PhiUSIIL training data every legitimate URL is a bare
homepage served over https://www., while phishing URLs often carry paths and plain http. Keeping the
scheme, the leading "www." or the path would let a model learn those collection artefacts instead of
anything about phishing (see src/shortcut_audit.py), so they are removed here.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

# Multi-label public suffixes that matter for this data (a compact stand-in for the Public Suffix List).
MULTI_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "ltd.uk", "plc.uk", "me.uk", "net.uk", "com.au", "net.au",
    "org.au", "edu.au", "gov.au", "co.nz", "org.nz", "co.za", "org.za", "co.in", "net.in", "org.in",
    "gov.in", "ac.in", "co.jp", "ne.jp", "or.jp", "ac.jp", "com.br", "net.br", "org.br", "gov.br",
    "com.cn", "net.cn", "org.cn", "gov.cn", "com.mx", "org.mx", "com.ar", "com.tr", "org.tr", "gov.tr",
    "com.sg", "com.my", "com.hk", "com.tw", "com.ua", "com.pl", "com.co", "com.pe", "com.ve", "com.ng",
    "com.pk", "com.bd", "com.vn", "com.ph", "com.eg", "com.sa", "co.kr", "or.kr", "co.id", "or.id",
    "co.il", "org.il", "co.th", "in.th", "com.es", "com.gr", "com.ru", "co.ke", "co.tz", "com.np",
}
# Shared hosting / site-builder platforms: anyone can create a subdomain on these, so (like the private
# section of the Public Suffix List) the "registered domain" is the customer's subdomain.
SHARED_HOSTING = {
    "000webhostapp.com", "weebly.com", "weeblysite.com", "wixsite.com", "godaddysites.com", "blogspot.com",
    "firebaseapp.com", "web.app", "pages.dev", "workers.dev", "netlify.app", "vercel.app", "github.io",
    "herokuapp.com", "glitch.me", "repl.co", "replit.dev", "azurewebsites.net", "appspot.com",
    "web.core.windows.net", "sharepoint.com", "myshopify.com", "wordpress.com", "square.site",
    "ipfs.io", "infura-ipfs.io", "dweb.link", "cloudflare-ipfs.com", "fleek.co", "on.fleek.co",
    "surge.sh", "framer.app", "framer.website", "webflow.io", "carrd.co", "mystrikingly.com",
    "jimdosite.com", "yolasite.com", "site123.me", "wcomhost.com", "ngrok.io", "ngrok-free.app",
    "translate.goog", "r2.dev", "onrender.com", "fly.dev", "gitbook.io", "notion.site", "start.page",
}
BRANDS = [
    "paypal", "apple", "icloud", "microsoft", "outlook", "office365", "office", "onedrive", "netflix",
    "amazon", "metamask", "coinbase", "binance", "facebook", "instagram", "whatsapp", "google", "gmail",
    "dhl", "usps", "fedex", "chase", "wellsfargo", "bankofamerica", "citibank", "hsbc", "barclays",
    "santander", "natwest", "lloyds", "adobe", "dropbox", "docusign", "linkedin", "steam", "roblox",
    "trustwallet", "ledger", "blockchain", "opensea", "uniswap", "kraken", "telegram", "yahoo", "aol",
    "att", "verizon", "irs", "hmrc", "ebay", "walmart", "costco", "spotify", "discord", "twitter",
]
SUSPICIOUS = [
    "login", "logon", "signin", "sign-in", "secure", "security", "verify", "verification", "account",
    "update", "wallet", "support", "auth", "confirm", "banking", "recover", "recovery", "unlock",
    "billing", "webscr", "invoice", "payment", "suspend", "alert", "claim", "reward", "bonus", "free",
    "gift", "airdrop", "connect", "restore", "validate", "service", "helpdesk", "customer", "official",
]
FEATURES = [
    "host_len", "n_labels", "n_sub_labels", "sub_len", "reg_label_len", "longest_label", "n_digits",
    "digit_ratio", "n_hyphens", "hyphen_ratio", "entropy", "reg_entropy", "vowel_ratio", "max_consonant_run",
    "max_digit_run", "digit_letter_switches", "is_ip", "punycode", "tld_len", "shared_hosting",
    "brand_in_host", "brand_off_domain", "n_suspicious", "n_tokens", "avg_token_len", "hex_token",
    "repeat_run", "www_inside", "tld_numeric_like", "reg_has_digit",
]
CATEGORICAL = ["tld"]
_IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_VOWELS = set("aeiou")


def normalise_host(url: str) -> str:
    """Lower-cased hostname without scheme, port, credentials or a leading www."""
    url = str(url).strip().lower()
    if "://" not in url:
        url = "http://" + url
    host = urlsplit(url).hostname or ""
    host = host.strip(".")
    while host.startswith("www.") or re.match(r"^www\d\.", host):
        host = host.split(".", 1)[1] if "." in host else host
        if host.count(".") == 0:
            break
    return host


def split_host(host: str) -> tuple[str, str, str]:
    """Return (subdomain, registered_domain, suffix). The registered domain includes its suffix."""
    if _IP.match(host):
        return "", host, ""
    labels = host.split(".")
    for k in (3, 2):  # shared-hosting suffixes like web.core.windows.net / weebly.com
        if len(labels) > k and ".".join(labels[-k:]) in SHARED_HOSTING:
            reg = ".".join(labels[-(k + 1):])
            return ".".join(labels[: -(k + 1)]), reg, ".".join(labels[-k:])
    n_suffix = 2 if len(labels) >= 3 and ".".join(labels[-2:]) in MULTI_SUFFIXES else 1
    reg = ".".join(labels[-(n_suffix + 1):])
    return ".".join(labels[: -(n_suffix + 1)]), reg, ".".join(labels[-n_suffix:])


def registered_domain(host: str) -> str:
    return split_host(host)[1]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    c = Counter(s)
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def _max_run(s: str, pred) -> int:
    best = cur = 0
    for ch in s:
        cur = cur + 1 if pred(ch) else 0
        best = max(best, cur)
    return best


def host_features(host: str) -> dict:
    sub, reg, suffix = split_host(host)
    labels = host.split(".") if host else [""]
    reg_label = reg[: -(len(suffix) + 1)] if suffix and reg.endswith("." + suffix) else reg
    on_shared = suffix in SHARED_HOSTING
    letters = [c for c in host if c.isalpha()]
    tokens = [t for t in re.split(r"[.\-_]", host) if t]
    brand_hits = [b for b in BRANDS if b in host]
    brand_owner = any(reg_label == b for b in brand_hits)  # e.g. paypal.com itself, not paypal-verify.com
    switches = sum(1 for a, b in zip(host, host[1:]) if a.isdigit() != b.isdigit() and a.isalnum() and b.isalnum())
    tld = labels[-1] if labels else ""
    return {
        "host_len": len(host),
        "n_labels": len(labels),
        "n_sub_labels": len(sub.split(".")) if sub else 0,
        "sub_len": len(sub),
        "reg_label_len": len(reg_label),
        "longest_label": max((len(l) for l in labels), default=0),
        "n_digits": sum(c.isdigit() for c in host),
        "digit_ratio": sum(c.isdigit() for c in host) / max(len(host), 1),
        "n_hyphens": host.count("-"),
        "hyphen_ratio": host.count("-") / max(len(host), 1),
        "entropy": _entropy(host),
        "reg_entropy": _entropy(reg_label),
        "vowel_ratio": sum(c in _VOWELS for c in letters) / max(len(letters), 1),
        "max_consonant_run": _max_run(host, lambda c: c.isalpha() and c not in _VOWELS),
        "max_digit_run": _max_run(host, str.isdigit),
        "digit_letter_switches": switches,
        "is_ip": int(bool(_IP.match(host))),
        "punycode": int("xn--" in host),
        "tld_len": len(tld),
        "shared_hosting": int(on_shared),
        "brand_in_host": len(brand_hits),
        "brand_off_domain": int(bool(brand_hits) and not brand_owner),
        "n_suspicious": sum(w in host for w in SUSPICIOUS),
        "n_tokens": len(tokens),
        "avg_token_len": float(np.mean([len(t) for t in tokens])) if tokens else 0.0,
        "hex_token": int(any(len(t) >= 16 and re.fullmatch(r"[0-9a-f]+", t) for t in tokens)),
        "repeat_run": _max_run_repeat(host),
        "www_inside": int("www" in host),
        "tld_numeric_like": int(any(c.isdigit() for c in tld)),
        "reg_has_digit": int(any(c.isdigit() for c in reg_label)),
        "tld": tld,
    }


def _max_run_repeat(s: str) -> int:
    best = cur = 1 if s else 0
    for a, b in zip(s, s[1:]):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    return best


def reasons(host: str) -> list[str]:
    """Human-readable warning signs for a hostname. Shown next to the model's verdict; not used by the model."""
    f = host_features(host)
    sub, reg, suffix = split_host(host)
    out = []
    brands = [b for b in BRANDS if b in host]
    if f["brand_off_domain"]:
        out.append(f"Uses the brand name '{brands[0]}' on a domain that does not belong to it ({reg})")
    if f["shared_hosting"]:
        out.append(f"Hosted on a free site-builder or hosting platform ({suffix}) where anyone can create a site")
    words = [w for w in SUSPICIOUS if w in host]
    if words:
        out.append("Contains words common in phishing hosts: " + ", ".join(words[:4]))
    if f["is_ip"]:
        out.append("Uses a raw IP address instead of a domain name")
    if f["punycode"]:
        out.append("Uses punycode (xn--), which can disguise look-alike characters")
    if f["n_hyphens"] >= 3:
        out.append(f"Has {f['n_hyphens']} hyphens, typical of keyword-stuffed phishing hosts")
    tokens = [t for t in re.split(r"[.\-]", host) if len(t) >= 10]
    randomish = [t for t in tokens if _entropy(t) > 3.3 and sum(c in "aeiou" for c in t) / len(t) < 0.3]
    if f["hex_token"] or randomish:
        out.append("Contains a long random-looking string")
    if f["n_sub_labels"] >= 3:
        out.append(f"Has {f['n_sub_labels']} levels of subdomain")
    if f["max_digit_run"] >= 5:
        out.append("Contains a long run of digits")
    return out


def feature_frame(hosts: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame([host_features(h) for h in hosts], index=hosts.index)
    df["tld"] = df["tld"].astype("category")
    return df
