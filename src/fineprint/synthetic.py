"""Counterfactual legal edits with labels that are known by construction.

Real labelled edits are scarce, so the change model first practises on edits we make ourselves.
Every rule takes a real clause and rewrites it either in a way that changes what the clause means
(drop a "not", move a deadline, add a recipient, remove an exception) or in a way that does not
(renumber a cross-reference, swap a synonym, fix a typo, reorder a list). The two groups are
deliberately matched in size: "Section 5" becoming "Section 6" and "5 days" becoming "6 days" look
the same to an edit distance and to a sentence embedding.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass

Rule = Callable[[str, random.Random], str | None]


@dataclass(frozen=True, slots=True)
class Rewrite:
    rule: str
    old: str
    new: str
    material: int


MATERIAL: dict[str, Rule] = {}
COSMETIC: dict[str, Rule] = {}


def _register(table: dict[str, Rule]) -> Callable[[Rule], Rule]:
    def add(rule: Rule) -> Rule:
        table[rule.__name__] = rule
        return rule

    return add


def _substitute_one(
    pattern: re.Pattern[str], text: str, rng: random.Random, make: Callable[[re.Match[str]], str]
) -> str | None:
    """Replace one random match of a pattern."""
    matches = list(pattern.finditer(text))
    if not matches:
        return None
    match = rng.choice(matches)
    return text[: match.start()] + make(match) + text[match.end() :]


def _tidy(text: str) -> str:
    text = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", text))
    return re.sub(r",\s*([.;,])", r"\1", text).strip()


# --------------------------------------------------------------------------------------------
# Edits that change the meaning
# --------------------------------------------------------------------------------------------

_NEGATED = re.compile(
    r"\b(will|may|can|shall|must|should|does|is|are|would|have|has) not\b|\bcannot\b|\bdo not \b"
    r"|\bnever \b|\b(?:won't|don't|can't|doesn't)\b",
    re.I,
)


@_register(MATERIAL)
def drop_negation(text: str, rng: random.Random) -> str | None:
    fixed = {"cannot": "can", "won't": "will", "don't": "", "can't": "can", "doesn't": "does"}

    def make(match: re.Match[str]) -> str:
        found = match.group().lower().strip()
        return match.group(1) if match.group(1) else fixed.get(found, "")

    return _substitute_one(_NEGATED, text, rng, make)


_PLAIN_MODAL = re.compile(r"\b(will|may|can|shall|must)\b(?! not| only| also be able)", re.I)
_PLAIN_VERB = re.compile(
    r"\b([Ww]e|[Yy]ou|[Tt]hey) (collect|share|sell|use|store|retain|disclose|process|own|have|"
    r"agree|need|receive|offer|provide|review|monitor|guarantee|transfer|access|keep)\b"
)


@_register(MATERIAL)
def add_negation(text: str, rng: random.Random) -> str | None:
    if rng.random() < 0.5:
        changed = _substitute_one(_PLAIN_VERB, text, rng, lambda m: f"{m[1]} do not {m[2]}")
        if changed:
            return changed
    return _substitute_one(_PLAIN_MODAL, text, rng, lambda m: f"{m[1]} not")


_DUTY = re.compile(r"\b(will|shall|must|are required to|is required to|agree to)\b", re.I)
_OPTION = re.compile(r"\b(may|might|can|could|should|are encouraged to)\b", re.I)


@_register(MATERIAL)
def weaken_duty(text: str, rng: random.Random) -> str | None:
    softer = ["may", "may, at our sole discretion,", "will use reasonable efforts to", "might"]
    return _substitute_one(_DUTY, text, rng, lambda m: rng.choice(softer))


@_register(MATERIAL)
def strengthen_duty(text: str, rng: random.Random) -> str | None:
    return _substitute_one(_OPTION, text, rng, lambda m: rng.choice(["must", "will", "shall"]))


_NUMBER_WORDS = "one two three four five six seven ten twelve fourteen fifteen thirty sixty ninety"
_QUANTITY = re.compile(
    rf"\b(\d{{1,3}}|{'|'.join(_NUMBER_WORDS.split())})(?: \(\d+\))?"
    r"(?=[ -](?:calendar |business |working |consecutive )?"
    r"(?:days?|months?|years?|hours?|weeks?|minutes?|percent|devices?|users?|accounts?)\b|%)",
    re.I,
)
_MONEY = re.compile(
    r"(?<=[$€£])\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,.]*(?= (?:USD|EUR|GBP|dollars|euros))"
)


@_register(MATERIAL)
def change_quantity(text: str, rng: random.Random) -> str | None:
    choices = ["3", "5", "7", "10", "14", "15", "21", "30", "45", "60", "90", "120", "180"]

    def make(match: re.Match[str]) -> str:
        current = match[1].lower()
        pool = choices if current.isdigit() else _NUMBER_WORDS.split()
        return rng.choice([choice for choice in pool if choice != current])

    def money(match: re.Match[str]) -> str:
        amounts = ["10", "25", "50", "75", "100", "250", "500", "1,000", "5,000", "10,000"]
        return rng.choice([amount for amount in amounts if amount != match.group().strip()])

    attempts = [(_MONEY, money), (_QUANTITY, make)]
    if rng.random() < 0.7:
        attempts.reverse()
    for pattern, replacement in attempts:
        if changed := _substitute_one(pattern, text, rng, replacement):
            return changed
    return None


_SHARING = re.compile(
    r"\b(?:shar(?:e|ed|ing)|disclos(?:e|ed|ing)|transfer(?:red)?|sell|sold|provide[ds]?|available)\b"
    r"[^.;:]{0,50}?\b(?:with|to) (?=our|the|third|other|any|service|affiliates|partners)",
    re.I,
)


@_register(MATERIAL)
def add_recipient(text: str, rng: random.Random) -> str | None:
    recipients = [
        "advertisers",
        "data brokers",
        "advertising networks",
        "our parent company",
        "analytics companies",
        "government agencies",
        "prospective buyers of our business",
        "social media platforms",
        "credit bureaus",
        "research partners",
        "insurers",
        "law enforcement",
    ]
    return _substitute_one(
        _SHARING, text, rng, lambda m: f"{m.group()}{rng.choice(recipients)} and "
    )


_DATA = re.compile(r"\b(?:information|data|content)\b(?=[ ,.;])", re.I)
_HANDLING = re.compile(r"\b(collect|use|process|store|receive|obtain|share|access|record)", re.I)


@_register(MATERIAL)
def add_data_type(text: str, rng: random.Random) -> str | None:
    if not re.search(
        r"\b(collect|use|process|store|receive|obtain|share|access|record)", text, re.I
    ):
        return None
    kinds = [
        "biometric identifiers",
        "voice recordings",
        "precise location",
        "health information",
        "browsing history",
        "contacts",
        "private messages",
        "keystroke patterns",
        "facial images",
        "purchase history",
        "government ID numbers",
        "inferences about your interests",
    ]
    joiner = rng.choice([", including {},", " (such as {})", " and {}", ", as well as {},"])
    return _substitute_one(_DATA, text, rng, lambda m: m.group() + joiner.format(rng.choice(kinds)))


_LIST = re.compile(
    r"((?:[\w'’/-]+ ){0,4}[\w'’/-]+)((?:, (?:[\w'’/-]+ ){0,4}[\w'’/-]+){1,8}),? (and|or) "
)


def _list_items(text: str, rng: random.Random) -> tuple[re.Match[str], list[str]] | None:
    matches = list(_LIST.finditer(text))
    if not matches:
        return None
    match = rng.choice(matches)
    items = [item.strip() for item in match.group(2).split(",") if item.strip()]
    return match, items


@_register(MATERIAL)
def drop_list_item(text: str, rng: random.Random) -> str | None:
    found = _list_items(text, rng)
    if not found:
        return None
    match, items = found
    items.pop(rng.randrange(len(items)))
    middle = "".join(f", {item}" for item in items)
    joiner = f"{',' if items else ''} {match.group(3)} "
    return text[: match.start(2)] + middle + joiner + text[match.end() :]


_EXCEPTIONS = [
    "unless you opt out in your account settings",
    "unless we notify you otherwise",
    "except where prohibited by law",
    "except for users on a free plan",
    "unless required by law",
    "provided that you have paid all outstanding fees",
    "except as described in this policy",
    "unless you are a business customer",
    "only if you have given us your consent",
    "except in cases of suspected fraud",
    "unless we decide otherwise in our sole discretion",
    "except where we have a legitimate interest",
    "subject to a processing fee",
    "but only for residents of the European Union",
]
_SENTENCE_END = re.compile(r"(?<=[a-z)])\.(?= [A-Z]|$)")


@_register(MATERIAL)
def add_exception(text: str, rng: random.Random) -> str | None:
    joiner = rng.choice([", ", " "])
    return _substitute_one(
        _SENTENCE_END, text, rng, lambda m: f"{joiner}{rng.choice(_EXCEPTIONS)}."
    )


_EXISTING_EXCEPTION = re.compile(
    r",? \b(?:unless|except(?: as| where| for| to)?|provided that|subject to|only if|other than)\b"
    r"[^.;:()]{8,120}(?=[.;)])",
    re.I,
)


@_register(MATERIAL)
def drop_exception(text: str, rng: random.Random) -> str | None:
    return _substitute_one(_EXISTING_EXCEPTION, text, rng, lambda m: "")


_SAFEGUARD = re.compile(
    r",? ?\b(?:with(?:out)? (?:your |our |any )?(?:prior |explicit |express |written |advance )*"
    r"(?:consent|notice|permission|approval|charge|liability)|free of charge|at no (?:additional )?"
    r"(?:cost|charge)|upon (?:your )?request|at any time|for any reason|in (?:our|its) sole "
    r"discretion|at (?:our|its) sole discretion)\b",
    re.I,
)
_SAFEGUARDS = [
    "without notice",
    "without your consent",
    "with your prior consent",
    "upon request",
    "at any time",
    "at our sole discretion",
    "free of charge",
    "for a fee",
    "without liability to you",
    "with at least 30 days' notice",
]


@_register(MATERIAL)
def drop_safeguard(text: str, rng: random.Random) -> str | None:
    return _substitute_one(_SAFEGUARD, text, rng, lambda m: "")


@_register(MATERIAL)
def add_safeguard(text: str, rng: random.Random) -> str | None:
    if not re.search(r"\b(we|you) (may|will|can|must|shall)\b", text, re.I):
        return None
    return _substitute_one(_SENTENCE_END, text, rng, lambda m: f" {rng.choice(_SAFEGUARDS)}.")


_PURPOSE = re.compile(
    r"\bto (?:provide|improve|operate|maintain|develop|personali[sz]e|support|deliver)\b"
    r"[^.;:,]{4,60}(?=[.;,])",
    re.I,
)


@_register(MATERIAL)
def add_purpose(text: str, rng: random.Random) -> str | None:
    purposes = [
        "to train artificial intelligence models",
        "to show you targeted advertising",
        "to build a profile of your interests",
        "for marketing purposes",
        "to develop new machine learning features",
        "to assess your creditworthiness",
        "to measure the performance of ads",
        "to comply with requests from authorities",
    ]
    return _substitute_one(_PURPOSE, text, rng, lambda m: f"{m.group()} and {rng.choice(purposes)}")


# --------------------------------------------------------------------------------------------
# Edits that keep the meaning
# --------------------------------------------------------------------------------------------

_SYNONYMS = [
    ("prior to", "before"),
    ("in order to", "to"),
    ("utilize", "use"),
    ("purchase", "buy"),
    ("such as", "like"),
    ("obtain", "get"),
    ("assist", "help"),
    ("commence", "begin"),
    ("pursuant to", "under"),
    ("in accordance with", "according to"),
    ("in connection with", "related to"),
    ("with respect to", "regarding"),
    ("personal information", "personal data"),
    ("individuals", "people"),
    ("website", "site"),
    ("web site", "website"),
    ("mobile application", "mobile app"),
    ("applications", "apps"),
    ("ensure", "make sure"),
    ("inform", "tell"),
    ("contact us", "get in touch with us"),
    ("please contact", "contact"),
    ("for example", "for instance"),
    ("including but not limited to", "including"),
    ("including, without limitation,", "including"),
    ("additional", "more"),
    ("via", "through"),
    ("sufficient", "enough"),
    ("modify", "change"),
    ("modifications", "changes"),
    ("terminate", "end"),
    ("following", "below"),
    ("applicable law", "the law"),
    ("these terms", "this agreement"),
    ("this privacy policy", "this policy"),
    ("this privacy policy", "this privacy notice"),
    ("privacy policy", "privacy notice"),
    ("terms of service", "terms of use"),
    ("the services", "our services"),
    ("the service", "our service"),
    ("the platform", "our platform"),
    ("our website", "the website"),
    ("if you have any questions", "if you have questions"),
    ("we may also", "we also may"),
    ("at any time", "at any point in time"),
    ("subsequent", "later"),
    ("regarding", "about"),
    ("concerning", "about"),
    ("shall mean", "means"),
    ("as well as", "and"),
    ("in the event that", "if"),
    ("in the event of", "in case of"),
    ("set forth in", "described in"),
    ("set out in", "described in"),
    ("described below", "listed below"),
    ("receive", "get"),
    ("sign up", "register"),
    ("log in", "sign in"),
    ("customers", "clients"),
    ("permit", "allow"),
    ("permitted", "allowed"),
    ("prohibited", "forbidden"),
    ("until such time as", "until"),
    ("e-mail", "email"),
    ("internet", "Internet"),
    ("click on", "select"),
    ("click", "tap"),
    ("minors", "children under the age of majority"),
    ("submit a request", "make a request"),
    ("third parties", "third-party companies"),
]


def _match_case(source: str, replacement: str) -> str:
    return replacement[0].upper() + replacement[1:] if source[:1].isupper() else replacement


@_register(COSMETIC)
def swap_synonyms(text: str, rng: random.Random) -> str | None:
    pairs = [pair if rng.random() < 0.5 else pair[::-1] for pair in _SYNONYMS]
    rng.shuffle(pairs)
    wanted, changed, touched = rng.randint(1, 4), text, []
    for source, target in pairs:
        if len(touched) == wanted:
            break
        if source.lower() in {"to", "use", "get", "end", "more", "and", "about", "below", "if"}:
            continue
        if any(source.lower() in word or word in source.lower() for word in touched):
            continue
        pattern = re.compile(rf"\b{re.escape(source)}\b", re.I)
        if pattern.search(changed):
            changed = pattern.sub(lambda m, t=target: _match_case(m.group(), t), changed, count=2)
            touched += [source.lower(), target.lower()]
    return changed if touched else None


_CONTRACTIONS = [
    ("do not", "don't"),
    ("does not", "doesn't"),
    ("will not", "won't"),
    ("cannot", "can't"),
    ("we will", "we'll"),
    ("we have", "we've"),
    ("you are", "you're"),
    ("we are", "we're"),
    ("it is", "it's"),
    ("you will", "you'll"),
    ("are not", "aren't"),
    ("is not", "isn't"),
]


@_register(COSMETIC)
def contract(text: str, rng: random.Random) -> str | None:
    changed = text
    forward = rng.random() < 0.6
    for long, short in _CONTRACTIONS:
        source, target = (long, short) if forward else (short, long)
        changed = re.sub(
            rf"\b{source}\b",
            lambda m, t=target: _match_case(m.group(), t),
            changed,
            flags=re.I,
        )
    return changed if changed != text else None


_REFERENCE = re.compile(
    r"\b(Section|Sections|Clause|Article|Paragraph|Schedule|Annex|Appendix|Exhibit|Part|Step) "
    r"\d+(?:\.\d+)*(?:\([a-z]\))?",
    re.I,
)


@_register(COSMETIC)
def renumber_reference(text: str, rng: random.Random) -> str | None:
    def make(match: re.Match[str]) -> str:
        current = int(re.search(r"\d+", match.group())[0])
        number = rng.choice([value for value in range(1, 25) if value != current])
        return f"{match[1]} {number}" + (f".{rng.randint(1, 9)}" if "." in match.group() else "")

    if _REFERENCE.search(text):
        return _substitute_one(_REFERENCE, text, rng, make)
    names = ["Section", "Clause", "Article", "Paragraph"]
    number = rng.randint(2, 20)
    phrase = f" (see {rng.choice(names)} {number})"
    if rng.random() < 0.35:
        return _substitute_one(_SENTENCE_END, text, rng, lambda m: f"{phrase}.")
    return None


_MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
_MONTH = f"(?:{'|'.join(_MONTHS)})"
_DATE = re.compile(rf"\b{_MONTH} \d{{1,2}},? \d{{4}}|\b\d{{1,2}} {_MONTH} \d{{4}}")


_VERSION_LINE = re.compile(r"\b(updated?|effective|revised|modified|posted|version|as of)\b", re.I)


@_register(COSMETIC)
def change_date(text: str, rng: random.Random) -> str | None:
    if not _VERSION_LINE.search(text):
        return None

    def make(match: re.Match[str]) -> str:
        month, day, year = rng.choice(_MONTHS), rng.randint(1, 28), rng.randint(2015, 2026)
        if match.group()[0].isdigit():
            return f"{day} {month} {year}"
        return f"{month} {day}, {year}"

    return _substitute_one(_DATE, text, rng, make)


_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\w")
_URL = re.compile(r"\b(?:https?://|www\.)[^\s)>,]+\w")


@_register(COSMETIC)
def change_contact(text: str, rng: random.Random) -> str | None:
    boxes = ["privacy", "support", "legal", "help", "dpo", "contact", "care", "hello", "data"]
    pages = ["privacy", "legal/terms", "help", "support/contact", "policies", "about/legal"]
    hosts = ["www.example.com", "help.example.com", "example.org", "support.example.net"]
    if _EMAIL.search(text):
        return _substitute_one(
            _EMAIL, text, rng, lambda m: f"{rng.choice(boxes)}@{m.group().split('@')[1]}"
        )
    return _substitute_one(
        _URL, text, rng, lambda m: f"https://{rng.choice(hosts)}/{rng.choice(pages)}"
    )


@_register(COSMETIC)
def change_typography(text: str, rng: random.Random) -> str | None:
    options = [
        lambda t: re.sub(r"\bthird[ -]party\b", rng.choice(["third-party", "third party"]), t),
        lambda t: re.sub(r"(\w), (and|or)\b", r"\1 \2", t),
        lambda t: re.sub(r"(\w+, [\w ]+) (and|or) ", r"\1, \2 ", t, count=2),
        lambda t: re.sub(
            r"\b(Services?|Terms|Users?|Content|Site|Platform|Personal Data)\b",
            lambda m: m.group().lower(),
            t,
        ),
        lambda t: re.sub(
            r"\b(services?|terms|users?|content|site|platform|personal data)\b",
            lambda m: m.group().title(),
            t,
        ),
        lambda t: re.sub(r"[“”\"]", "", t),
        lambda t: re.sub(r"; ", ". ", t, count=1),
        lambda t: re.sub(r"\((\w)\) ", lambda m: f"{m[1]}. ", t),
        lambda t: re.sub(r" \(([^)]{3,60})\)", r", \1,", t, count=1),
        lambda t: re.sub(r"[’']s\b", "s'", t, count=1),
        lambda t: t.rstrip(".") if t.endswith(".") else t + ".",
        lambda t: t.upper() if len(t) < 300 else t,
    ]
    rng.shuffle(options)
    for option in options:
        changed = option(text)
        if changed != text:
            return changed
    return None


@_register(COSMETIC)
def reorder_list(text: str, rng: random.Random) -> str | None:
    found = _list_items(text, rng)
    if not found or len(found[1]) < 2:
        return None
    match, items = found
    order = items[:]
    rng.shuffle(order)
    if order == items:
        order.reverse()
    return text[: match.start(2)] + "".join(f", {i}" for i in order) + text[match.end(2) :]


@_register(COSMETIC)
def fix_typo(text: str, rng: random.Random) -> str | None:
    """Misspell one or two words. Callers swap old and new half of the time."""
    words = text.split(" ")
    long = [index for index, word in enumerate(words) if re.fullmatch(r"[a-z]{5,}[,.;]?", word)]
    if not long:
        return None
    for index in rng.sample(long, min(len(long), rng.randint(1, 2))):
        word, spot = words[index], rng.randrange(1, 4)
        words[index] = rng.choice(
            [
                word[:spot] + word[spot + 1 :],
                word[:spot] + word[spot + 1] + word[spot] + word[spot + 2 :],
                word[:spot] + word[spot] + word[spot:],
            ]
        )
    return " ".join(words)


_CONDITION = r"(if|when|where|unless|before|after|until|while|once)"
_CONDITION_FIRST = re.compile(rf"^{_CONDITION} ([^,.;:]{{8,140}}), ([^.;:]{{10,220}})\.$", re.I)
_CONDITION_LAST = re.compile(rf"^([^.;:]{{10,220}}?) {_CONDITION} ([^,.;:]{{8,140}})\.$")
_OPENERS = re.compile(r"^(We|You|The|Our|Your|This|These|Those|Any|All|It|They|If|Users|A|An)\b")


@_register(COSMETIC)
def move_condition(text: str, rng: random.Random) -> str | None:
    """ "If you ask, we delete it." and "We delete it if you ask." say the same."""
    if match := _CONDITION_FIRST.match(text):
        word, condition, rest = match.groups()
        return f"{rest[0].upper()}{rest[1:]} {word.lower()} {condition}."
    if (match := _CONDITION_LAST.match(text)) and _OPENERS.match(text):
        rest, word, condition = match.groups()
        return f"{word.capitalize()} {condition}, {rest[0].lower()}{rest[1:]}."
    return None


_PARTICIPLES = {
    "access": "accessed", "cancel": "cancelled", "change": "changed", "collect": "collected",
    "combine": "combined", "delete": "deleted", "disclose": "disclosed", "keep": "kept",
    "limit": "limited", "modify": "modified", "monitor": "monitored", "obtain": "obtained",
    "process": "processed", "protect": "protected", "provide": "provided", "receive": "received",
    "record": "recorded", "remove": "removed", "retain": "retained", "review": "reviewed",
    "sell": "sold", "send": "sent", "share": "shared", "store": "stored", "suspend": "suspended",
    "terminate": "terminated", "transfer": "transferred", "update": "updated", "use": "used",
}  # fmt: skip
_BE = {
    "": "{be}", "do not ": "{be} not", "never ": "{be} never", "may ": "may be",
    "will ": "will be", "can ": "can be", "must ": "must be", "shall ": "shall be",
    "may not ": "may not be", "will not ": "will not be", "cannot ": "cannot be",
}  # fmt: skip
_STOP_NOUN = r"(?:you|we|us|that|which|such|and|or|with|for|to|when|if|in|from|on|as)\b"
_ACTIVE = re.compile(
    rf"\bwe ((?:do not|never|may not|will not|cannot|may|will|can|must|shall) )?"
    rf"({'|'.join(_PARTICIPLES)}) "
    rf"((?:your|the|this|these|any|certain|such|personal|some|all)(?: (?!{_STOP_NOUN})[\w’'-]+)"
    r"{1,4}?)(?= (?:with|for|to|when|if|in|from|on|until|unless|as|at|without|only|where)\b|[.,;])",
    re.I,
)


@_register(COSMETIC)
def make_passive(text: str, rng: random.Random) -> str | None:
    """Turn "We may share your data" into "Your data may be shared by us"."""

    def make(match: re.Match[str]) -> str:
        helper, verb, thing = (match[1] or "").lower(), match[2].lower(), match[3]
        last = thing.split()[-1].lower()
        plural = last in ("data", "children", "people") or re.search(r"[^s]s$", last)
        be = _BE[helper].format(be="are" if plural else "is")
        opens = match.start() == 0 or text[match.start() - 2] in ".:"
        first = thing[0].upper() if opens else thing[0].lower()
        by = " by us" if rng.random() < 0.5 else ""
        return f"{first}{thing[1:]} {be} {_PARTICIPLES[verb]}{by}"

    return _substitute_one(_ACTIVE, text, rng, make)


_POINTERS = [
    "For more information, please visit our Help Center.",
    "Please read this section carefully.",
    "Learn more about how this works on our support pages.",
    "If you have any questions, please contact our support team.",
    "We value your trust and take your privacy seriously.",
    "See the table below for details.",
    "This section explains how this works in practice.",
    "Thank you for being part of our community.",
    "You can find a summary of the main points at the top of this page.",
    "Capitalized terms are defined in the glossary at the end of this document.",
    "Here are some examples to help you understand what this means.",
    "We have tried to keep this document as clear and simple as possible.",
    "A printable version of this page is available on our website.",
    "Headings are for convenience only.",
    "To learn more, read our frequently asked questions.",
    "We want you to understand your options.",
    "This page was previously available in our Legal Center.",
    "Click here to view the previous version of this document.",
]


@_register(COSMETIC)
def add_pointer(text: str, rng: random.Random) -> str | None:
    pointer = rng.choice(_POINTERS)
    return f"{text} {pointer}" if rng.random() < 0.7 else f"{pointer} {text}"


@_register(COSMETIC)
def rename_brand(text: str, rng: random.Random) -> str | None:
    """Give a name that appears in the middle of a sentence a new brand or legal suffix."""
    names = re.findall(r"(?<=[a-z,] )([A-Z][a-z]{3,})(?= [a-z])", text)
    names = [name for name in names if name not in _MONTHS and name not in _COMMON_CAPITALS]
    if not names:
        return None
    name = rng.choice(names)
    fresh = rng.choice(["Lumina", "Meta", "Northwind", "Orbit", "Alphabet", "Kestrel", "Nimbus"])
    target = rng.choice([f"{name}, Inc.", f"{name} Group", fresh, f"{name} app", f"the {name}"])
    return re.sub(rf"\b{name}\b", target, text)


_COMMON_CAPITALS = {
    "Terms", "Services", "Service", "Content", "User", "Users", "Site", "Platform", "Policy",
    "Privacy", "Agreement", "Account", "Website", "Software", "Personal", "Data", "Information",
    "Customer", "Customers", "Party", "Parties", "Member", "Members", "State", "Subscription",
    "Seller", "Buyer", "Product", "Products", "Order", "Section", "European", "Union", "United",
}  # fmt: skip


# --------------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------------

_SUBSTANTIVE = re.compile(
    r"\b(we|you|company|provider|user|member)\b[^.]{0,40}\b(may|must|will|shall|agree|cannot|not|"
    r"collect|share|retain|sell|waive|consent|liable|responsible|entitled|required)\b",
    re.I,
)
_EMPTY_TALK = re.compile(
    r"\b(learn more|more information|click here|contact us|please read|help cent(er|re)|see our|"
    r"visit our|questions|this (section|policy|page) (explains|describes))\b",
    re.I,
)


def is_substantive(sentence: str) -> bool:
    """A sentence that states a right, duty or data practice."""
    if not 8 <= len(sentence.split()) <= 45 or _EMPTY_TALK.search(sentence):
        return False
    return bool(_SUBSTANTIVE.search(sentence))


def splice(text: str, sentence: str, rng: random.Random) -> str:
    """Put a sentence at the start, the end or between two sentences of a clause."""
    pieces = re.split(r"(?<=[a-z)]\.) (?=[A-Z])", text)
    pieces.insert(rng.randint(0, len(pieces)), sentence)
    return " ".join(pieces)


class Generator:
    """Draw labelled rewrites, keeping the two classes and the rules within a class balanced."""

    def __init__(self, sentences: list[str], seed: int = 0) -> None:
        self.rng = random.Random(seed)
        self.sentences = [sentence for sentence in sentences if is_substantive(sentence)]
        self.counts = {rule: 0 for rule in [*MATERIAL, *COSMETIC, "splice_sentence"]}

    def apply(self, rules: dict[str, Rule], text: str) -> tuple[str, str] | None:
        """Change a text with one rule, trying the least used rules first."""
        names = [*rules, "splice_sentence"] if rules is MATERIAL and self.sentences else [*rules]
        names.sort(key=lambda name: (self.counts[name] + 1) * (0.5 + self.rng.random()))
        for name in names:
            if name == "splice_sentence":
                changed = splice(text, self.rng.choice(self.sentences), self.rng)
            else:
                changed = rules[name](text, self.rng)
            if changed:
                changed = _tidy(changed)
                if changed and changed != _tidy(text):
                    self.counts[name] += 1
                    return name, changed
        return None

    def draw(self, text: str) -> Rewrite | None:
        """Make one labelled edit from a clause, or None when no rule fits."""
        text = _tidy(text)
        material = int(self.rng.random() < 0.5)
        result = self.apply(MATERIAL if material else COSMETIC, text)
        if not result:
            return None
        name, changed = result
        # Real edits often mix a change of substance with a tidy-up, or stack several tidy-ups.
        if self.rng.random() < 0.35:
            extra = self.apply(COSMETIC, changed)
            if extra:
                name, changed = f"{name}+{extra[0]}", extra[1]
        old, new = (text, changed) if self.rng.random() < 0.6 else (changed, text)
        return Rewrite(name, old, new, material)
