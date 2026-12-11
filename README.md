# Phishing URL Detector: shortcut-free hostname classification with out-of-distribution testing

Scores a URL's hostname as **SAFE**, **SUSPICIOUS** or **PHISHING** and explains why. It combines three models (LightGBM on 30 lexical features, a character n-gram logistic regression and a character-level CNN), applies isotonic calibration, and is served through a **FastAPI REST API** and a **Streamlit web app**.

**Live demo: [phishing-url-detector-ek6jpujow55uirrembuex6.streamlit.app](https://phishing-url-detector-ek6jpujow55uirrembuex6.streamlit.app)** (free hosting; if it has been idle, it takes a minute to wake up)

The main finding: the usual benchmark for this task can be "solved" by one line about the URL's format. This project removes that shortcut and reports how the model does on sites it has never seen.

![External test](images/external_v1_vs_v2.png)

## 1. The problem with the benchmark

[PhiUSIIL](https://archive.ics.uci.edu/dataset/967) (235,795 URLs) is the standard dataset for this task, and many projects report about 99.9% accuracy on it. In PhiUSIIL, every legitimate URL is a bare homepage that begins with `https://www.`, while many phishing URLs have a path or plain `http`. As a result ([src/shortcut_audit.py](src/shortcut_audit.py)):

| Classifier, on PhiUSIIL as published | Accuracy |
|---|---|
| Always "legitimate" | 57.2% |
| Rule: *URL does not start with `https://www.`* | **99.0%** |
| Rule: *has a path OR does not start with `https://www.`* | 99.6% |
| LightGBM on all 50 published features | 100.0% |
| LightGBM on `URLSimilarityIndex` alone | 99.7% |

![Shortcut audit](images/shortcut_audit.png)

A model trained on the raw URLs learns how the data was collected, not what phishing looks like. It would flag `http://bbc.co.uk/news` and approve `https://www.paypal-verify.xyz`.

## 2. Method

**Input.** Only the hostname is scored. The scheme, port, path and a leading `www.`/`wwwN.` are removed ([src/urlfeatures.py](src/urlfeatures.py)). After de-duplication this leaves 219,029 unique PhiUSIIL hosts.

**Grouped splits.** Hosts are grouped by registered domain, so `mail.x.com` and `x.com` always fall in the same split. Domain parsing is written in-house: it handles multi-part suffixes (`co.uk`, `com.au`) and treats subdomains of shared hosting such as `weebly.com`, `pages.dev` and `000webhostapp.com` as separate sites, like the private section of the Public Suffix List.

**Model** ([src/model.py](src/model.py), [src/charcnn.py](src/charcnn.py)):
1. **LightGBM** on 30 hand-crafted features plus the TLD as a categorical. Features include entropy, digit and hyphen ratios, consonant runs, brand names outside their own domain, phishing keywords, punycode, IP hosts and shared hosting.
2. **Logistic regression** on character 2–5-gram TF-IDF (400k features).
3. **Character CNN** in PyTorch: an embedding, parallel convolutions of width 3, 5 and 7, global max-pooling and an MLP, trained with AdamW, a one-cycle learning rate and early stopping.
4. **Blend weights** are chosen on validation log-loss over a 0.05 grid, followed by **isotonic calibration**.
5. **Three verdict bands.** The thresholds are set on validation data so that at least 97% of PHISHING verdicts are phishing and at least 97% of SAFE verdicts are legitimate. Everything in between is SUSPICIOUS, meaning "check by hand".

**External test, from sources unseen in training** ([src/data.py](src/data.py)):
- 25,000 active phishing domains from [Phishing.Database](https://github.com/mitchellkrogza/Phishing.Database), downloaded 11 Dec 2026, split 50/50 by registered domain.
- 25,000 popular legitimate domains (Tranco top 100k).
- 24,980 real legitimate **subdomains** from Tranco's list that includes subdomains. These test the "has a subdomain, so it's phishing" bias.
- Any domain shared with PhiUSIIL or the training data is removed. The code asserts there is no overlap.

**Two model versions.** v1 is trained on PhiUSIIL only. v2 adds 165k extra hosts: the other half of Phishing.Database plus Tranco sites ranked below 100k.

## 3. Results

### PhiUSIIL, test sites never seen in training (43,931 hosts, 38.7% phishing)

| Model | ROC-AUC | PR-AUC | Accuracy | F1 |
|---|---|---|---|---|
| Majority class | 0.500 | 0.387 | 61.3% | – |
| Rule: host has a subdomain | 0.720 | 0.580 | 75.0% | 0.645 |
| TLD only (LightGBM) | 0.791 | 0.711 | 75.9% | 0.583 |
| Lexical features (LightGBM) | 0.905 | 0.904 | 87.1% | 0.809 |
| Char n-gram logistic regression | 0.922 | 0.917 | 87.6% | 0.823 |
| Char-CNN | 0.915 | 0.912 | 87.5% | 0.816 |
| **v1 blend + calibration** | **0.927** | **0.920** | **88.5%** | **0.839** |

On this split, **29% of hosts get a PHISHING verdict, and 96.6% of those really are phishing**. A random split gives almost the same numbers (ROC-AUC 0.925 vs 0.927, both with the 2-component model), because each hostname appears only once after de-duplication. The big inflation in published results comes from the URL-format shortcut, not from the split.

![Model comparison](images/model_comparison.png)

### External test (74,980 hosts never seen in training)

| | v1: PhiUSIIL only | **v2: + extra data** |
|---|---|---|
| ROC-AUC, all | 0.766 | **0.897** |
| PR-AUC, all | 0.694 | **0.870** |
| ROC-AUC, phishing vs popular domains | 0.871 | **0.927** |
| Fresh phishing caught (score ≥ 0.5) | 80.5% | 80.2% |
| Popular domains wrongly flagged | 24.7% | **8.8%** |
| Real subdomains wrongly flagged | 90.4% | **25.2%** |
| Precision of PHISHING verdicts | 43.2% | **82.5%** |

A model trained on PhiUSIIL alone flags **90% of real subdomains** such as `docs.python.org`, because in PhiUSIIL a subdomain almost always means phishing. Adding a modest amount of more varied data fixes most of this. Phishing recall stays the same while false alarms drop by roughly three to four times.

![Verdicts](images/score_bands.png)

**Calibration.** On PhiUSIIL the calibrated scores match observed rates. On the external data the model is overconfident: hosts scored 0.6–0.8 are phishing only about 30% of the time, because the base rate and the type of site differ. Recalibrate before deploying anywhere new.

![Calibration](images/calibration.png)

### With a known-good allowlist (served version)

Real filters do not score `google.com` from scratch. The API and app mark the **9,923 most popular registered domains** (Tranco top 10k, minus any whose bare domain is in the phishing feed) as SAFE. Phishing on `anything.weebly.com` is still scored, because shared-hosting subdomains count as separate sites. With the allowlist on the external test ([src/allowlist.py](src/allowlist.py)), the share of popular domains given a PHISHING verdict falls from 3.2% to 2.8%, and real subdomains from 12.5% to 7.4%. No phishing host is allowlisted. These are reported separately from the model-only numbers above, which stay the honest estimate.

### Beyond the hostname: does domain age help?

The hostname is only one signal. To measure how much a second one adds, [src/domain_age.py](src/domain_age.py) looked up the registration date of 2,000 external-test domains through **RDAP** (the successor of WHOIS). It asks each registry's own server, as listed in IANA's bootstrap file, at a polite rate. Shared-hosting sites were excluded, because the age of `weebly.com` says nothing about a site on it.

What the lookups returned:

| | Phishing | Legitimate |
|---|---|---|
| Registration date found | 279 | 790 |
| **Not found: domain already deleted or taken down** | **548** | 1 |
| TLD has no public RDAP (e.g. `.de`, `.io`) | 151 | 187 |
| Lookup refused or failed (dropped) | 22 | 22 |

More than half of the phishing domains had already disappeared from their registries, so "no record" mostly means "taken down after it was reported". A model can't know that while an attack is live. The fair comparison therefore uses **only domains with a registration date** (279 phishing, 790 legitimate), with 5-fold cross-validated logistic regression on the model score and log-age ([src/domain_age_fair.py](src/domain_age_fair.py)):

| On domains with a registration date | ROC-AUC (95% CI) |
|---|---|
| Hostname model score only | 0.725 (0.692–0.759) |
| Domain age only | 0.726 (0.693–0.759) |
| **Model score + domain age** | **0.765 (0.733–0.796)** |
| Gain from adding age | **+0.040 (+0.018 to +0.063)** |

18% of these phishing domains were under a year old, against 6% of legitimate ones. Age is about as informative as the whole hostname model on this subset, and the two together are clearly better than either alone. The subset is harder than the full test (AUC 0.725 vs 0.897): phishing domains that survive long enough to be looked up tend to be older, often compromised, sites. If "not found" is included as a feature, the gain rises to +0.062, but that figure is inflated by takedowns and is an upper bound. Legitimate test domains come from the Tranco top 100k and skew old, so real-world gains would be smaller.

The web app can look up a domain's age live and show it next to the verdict. It is shown as context and does not change the model score.

![Domain age](images/domain_age.png)

## 4. Try it

```bash
pip install -r requirements-dev.txt      # everything; requirements.txt alone is enough for the web app
python scripts/download_data.py          # PhiUSIIL, Phishing.Database, Tranco (about 130 MB)
python src/shortcut_audit.py
python src/data.py
python src/train.py                      # about 25 min on a laptop CPU
python src/allowlist.py
python src/domain_age.py                 # about 16 min of polite RDAP lookups (cached)
python src/domain_age_fair.py
python src/plots.py
pytest -q
```

The trained model (`models/phish_model.joblib`, 9 MB) is included, so the app and API run without retraining:

```bash
streamlit run app.py                     # web app: check one URL, check a batch, see the evaluation
uvicorn api.main:app --port 8000         # REST API, docs at http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"url": "http://secure-paypal-account-verify.weebly.com/login"}'
```
```json
{"url": "http://secure-paypal-account-verify.weebly.com/login",
 "host": "secure-paypal-account-verify.weebly.com",
 "registered_domain": "secure-paypal-account-verify.weebly.com",
 "verdict": "PHISHING", "phishing_probability": 1.0, "allowlisted": false,
 "warning_signs": ["Uses the brand name 'paypal' on a domain that does not belong to it (...)",
                   "Hosted on a free site-builder or hosting platform (weebly.com) where anyone can create a site",
                   "Contains words common in phishing hosts: secure, verify, account",
                   "Has 3 hyphens, typical of keyword-stuffed phishing hosts"]}
```

Endpoints: `GET /health`, `POST /predict {url}` and `POST /predict/batch {urls: [...]}` (up to 1,000 URLs).

## 5. Limitations

- **Hostname only.** Phishing pages on legitimate platforms (`sites.google.com/...`, `docs.google.com/forms/...`) or on hacked sites look clean by name and are out of scope. Domain age is measured as an add-on (it helps, +0.04 AUC) but is not part of the served score. A full system would also add page content, certificates and reputation feeds.
- **Label noise.** Phishing.Database is crowd-sourced and contains some parked or benign domains. Tranco ranks popularity, not safety.
- **Many SUSPICIOUS verdicts.** At 97% precision targets, about 65% of external hosts fall in the middle band. Lowering the targets trades fewer SUSPICIOUS verdicts for more errors.
- **Time.** PhiUSIIL dates from 2023 and the external phishing domains are from December 2026. Phishing patterns drift, so the model should be retrained regularly.
- The allowlist comes from the same Tranco ranking as part of the legitimate test set, so the allowlist figures are optimistic for the top 10k.

## 6. Project layout

```
scripts/download_data.py   download the three data sources
src/shortcut_audit.py      how far simple URL-format rules get on PhiUSIIL
src/urlfeatures.py         hostname parsing, 30 lexical features, plain-English warning signs
src/data.py                de-duplication, grouping and the leak-free external split
src/charcnn.py             character-level CNN (PyTorch)
src/model.py               blend, calibration and verdict bands
src/train.py               all experiments, writing results/metrics.json
src/allowlist.py           known-good list and its effect
src/domain_age.py          RDAP registration-date lookups and the domain-age study
src/domain_age_fair.py     the same comparison restricted to domains with a registration record
src/serving.py             scoring shared by the API and the app
src/plots.py               figures in images/
api/main.py                FastAPI service
app.py                     Streamlit app
tests/                     pytest: URL parsing, features and API
```

## Data and licences

- **PhiUSIIL Phishing URL Dataset:** Prasad & Chandra (2024), *Computers & Security*, UCI Machine Learning Repository, CC BY 4.0.
- **Phishing.Database:** [mitchellkrogza/Phishing.Database](https://github.com/mitchellkrogza/Phishing.Database). See that repository for its licence.
- **Tranco list:** Le Pochat et al. (2019), *NDSS*. [tranco-list.eu](https://tranco-list.eu)

Raw data is not stored in this repository. Run `scripts/download_data.py` to fetch it.
