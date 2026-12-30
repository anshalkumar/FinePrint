"""Group services by the company that writes their terms.

Instagram, WhatsApp and Facebook share legal text. Splitting data by service name would put near
copies of one clause on both sides of the train/test line, so splits are made by company instead.
"""

from __future__ import annotations

import hashlib
import re

_COMPANY_PATTERNS = {
    "alphabet": r"google|youtube|adsense|admob|gmail|android|gemini|firebase|fitbit|waze|looker",
    "meta": r"facebook|instagram|whatsapp|threads|messenger|\bmeta\b|oculus|llama",
    "microsoft": r"microsoft|bing|linkedin|skype|github|xbox|outlook|copilot|azure",
    "amazon": r"amazon|twitch|audible|imdb|\baws\b|goodreads",
    "apple": r"apple|app store|icloud|itunes|siri",
    "bytedance": r"tiktok|capcut|lemon8|douyin|doubao",
    "x": r"twitter|^x$|x ads|grok|xai|periscope",
    "wikimedia": r"wikipedia|wikimedia|wiktionary",
    "match-group": r"^match|tinder|okcupid|hinge|plenty ?of ?fish|meetic|parship",
    "bumble": r"badoo|bumble|fruitz",
    "ibm": r"\bibm\b|cloudant|red hat",
    "yahoo": r"yahoo|\baol\b|flickr|tumblr|verizon",
    "alibaba": r"alibaba|aliexpress|qwen|taobao",
    "tencent": r"wechat|tencent|weixin|hunyuan",
    "openai": r"openai|chatgpt|dall|sora",
    "anthropic": r"anthropic|claude",
    "mistral": r"mistral|le chat",
    "comcast": r"comcast|xfinity",
    "adobe": r"adobe|acrobat|behance",
    "atlassian": r"atlassian|trello|jira|bitbucket",
    "snap": r"snapchat|^snap",
    "expedia": r"expedia|hotels\.com|vrbo",
    "booking": r"booking|agoda|kayak|priceline",
    "salesforce": r"salesforce|slack|heroku|tableau",
    "wbd": r"cnn|\bhbo|warner|discovery",
}
_COMPILED = {company: re.compile(pattern, re.I) for company, pattern in _COMPANY_PATTERNS.items()}


def company_of(service: str) -> str:
    """Return the company behind a service, or the normalised service name itself."""
    for company, pattern in _COMPILED.items():
        if pattern.search(service):
            return company
    return re.sub(r"[^a-z0-9]+", "-", service.lower()).strip("-")


# Services that turned out to share an owner after the splits were fixed. Moving them now would move
# data between the splits, so `company_of` stays as it is and this table is only used for counting.
# (No training edit is a near copy of a dev or test edit: that was checked on the texts themselves.)
_OWNERS = {
    "alexa": "amazon",
    "blogger": "alphabet",
    "bolt-drivers": "bolt",
    "bolt-for-drivers": "bolt",
    "chrome-and-chrome-os": "alphabet",
    "crowdtangle": "meta",
    "graphcms": "hygraph",
    "local-guides": "alphabet",
    "msn": "microsoft",
    "stadia": "alphabet",
    "wolframalpha": "wolfram",
    "womans-day": "hearst-com",
}


def owner_of(service: str) -> str:
    """Like `company_of`, with a few more services put under one owner. Use it for counting."""
    company = company_of(service)
    return _OWNERS.get(company, company)


def split_of(service: str, salt: str = "fineprint-v1") -> str:
    """Assign a company to train (50%), dev (15%) or test (35%), always the same way."""
    digest = hashlib.sha256(f"{salt}:{company_of(service)}".encode()).digest()
    position = int.from_bytes(digest[:8], "big") / 2**64
    if position < 0.50:
        return "train"
    return "dev" if position < 0.65 else "test"
