import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from urlfeatures import FEATURES, host_features, normalise_host, reasons, registered_domain, split_host  # noqa: E402


def test_normalise_strips_scheme_www_port_path_and_case():
    assert normalise_host("HTTPS://WWW.Example.COM:8443/a/b?c=d") == "example.com"
    assert normalise_host("www2.bbc.co.uk/news") == "bbc.co.uk"
    assert normalise_host("http://user:pw@login.example.org") == "login.example.org"


def test_registered_domain_handles_multi_part_suffixes_and_shared_hosting():
    assert registered_domain("news.bbc.co.uk") == "bbc.co.uk"
    assert registered_domain("mail.google.com") == "google.com"
    assert split_host("paypal-login.weebly.com") == ("", "paypal-login.weebly.com", "weebly.com")
    assert registered_domain("192.168.1.10") == "192.168.1.10"


def test_brand_on_its_own_domain_is_not_flagged():
    assert host_features("paypal.com")["brand_off_domain"] == 0
    assert host_features("paypal-verify.com")["brand_off_domain"] == 1
    assert host_features("secure-paypal.weebly.com")["shared_hosting"] == 1


def test_every_feature_is_produced():
    f = host_features("a1-b2.example.co.uk")
    assert set(FEATURES) <= set(f)
    assert f["tld"] == "uk"


def test_reasons_explain_obvious_phishing_and_stay_quiet_on_plain_domains():
    assert reasons("secure-paypal-account-verify.weebly.com")
    assert reasons("wikipedia.org") == []
