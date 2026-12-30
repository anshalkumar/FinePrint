"""The names of everything the package predicts about an edit, in one place."""

import re

from fineprint.ai_clauses import STATEMENTS

# Does the edit change what the text means? Learned from the labelled edits.
MATERIAL = "material"
# Not an output but a second, lower cut-off for MATERIAL: from here on an edit might matter.
POSSIBLE = "possible"

# What does the clause say about training AI? Learned from the labelled AI clauses.
AI = tuple(f"ai:{name}" for name in STATEMENTS)

# Learned from UNFAIR-ToS (Lippi et al. 2019, as packaged by LexGLUE), in the order of its ids.
TERMS_TOPICS = (
    "topic:Limits on liability",
    "topic:Ending accounts",
    "topic:Changing the terms",
    "topic:Removing content",
    "topic:Agreeing by using",
    "topic:Governing law",
    "topic:Courts",
    "topic:Arbitration",
)

# Learned from OPP-115 (Wilson et al. 2016, as packaged by PrivacyGLUE), in the order of its ids.
PRIVACY_TOPICS = (
    "topic:Data retention",
    "topic:Data security",
    "topic:Do Not Track",
    "topic:Collecting data",
    "topic:Specific regions or groups",
    "other:Introduction",
    "topic:Changing the policy",
    "other:Not covered",
    "other:Contact details",
    "topic:Sharing data",
    "topic:Access and deletion",
    "topic:Choices and controls",
)

ALL = (MATERIAL, *AI, *TERMS_TOPICS, *PRIVACY_TOPICS)

_ABOUT_DATA = re.compile(r"privacy|cookie|tracker|data", re.I)


def topic_groups(doc_type: str) -> tuple[str, ...]:
    """Which clause types to look for in a document. An unknown document gets both kinds."""
    if not doc_type:
        return ("terms", "privacy")
    return ("privacy",) if _ABOUT_DATA.search(doc_type) else ("terms",)
