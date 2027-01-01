"""The questions that matter to most people, and where a company's documents answer them.

Each `Matter` has words that a clause about it uses (`cue`), and `Reading`s: patterns that say in
plain words what a matching clause does. The patterns are written to be narrow. A clause that fits
none of them is still quoted, but without a verdict, because a wrong verdict is worse than none.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from fineprint.ai_clauses import may_be_about_training, with_lead_in
from fineprint.outputs import AI
from fineprint.retrieval import Library, Passage
from fineprint.scorer import Reader

WATCH, GOOD, NOTE = "watch", "good", "note"
LEVELS = (WATCH, NOTE, GOOD)


def _pattern(text: str) -> re.Pattern[str]:
    return re.compile(text, re.I | re.X)


@dataclass(frozen=True, slots=True)
class Reading:
    """What a clause that fits `pattern`, and not `unless`, means for the reader."""

    level: str
    says: str
    pattern: re.Pattern[str]
    unless: re.Pattern[str] | None = None

    def fits(self, text: str) -> bool:
        return bool(self.pattern.search(text)) and not (self.unless and self.unless.search(text))


@dataclass(frozen=True, slots=True)
class Matter:
    name: str
    question: str  # as the page shows it, and as the cross-encoder reads it
    why: str
    cue: re.Pattern[str]
    asked: re.Pattern[str]  # a reader's question about this matter
    readings: tuple[Reading, ...] = field(default=())
    skip: re.Pattern[str] | None = None  # clauses that use the same words for something else
    featured: bool = True  # False: only the chat knows about it
    judged: bool = False  # the verdict comes from FinePrint's own network, not from patterns

    def reading(self, text: str) -> Reading | None:
        return next((reading for reading in self.readings if reading.fits(text)), None)


_CHILD = r"\b(?:child|children|minors?|under\s+(?:the\s+age\s+of\s+)?1[3-8]|teen|aged?\s+1[3-8])"

MATTERS = (
    Matter(
        "selling",
        "Do they sell or share your personal data?",
        "Data that is sold or passed on can end up with companies you never dealt with.",
        _pattern(r"\b(?:sell|sells|sold|selling|sale|rent|share|shares|sharing|disclose)\b"),
        _pattern(
            r"\b(?:sell|sells|selling|sold)\b.*\b(?:data|info\w*|me|details)\b"
            r"|\b(?:shar\w+|giv\w+|pass\w*|disclos\w+)\b.*\b(?:data|info\w*|details)\b"
            r"|\b(?:data|info\w*|details)\b.*\b(?:shared?|sold|third\ part\w+)\b"
        ),
        (
            Reading(
                GOOD,
                "Says it does not sell your data",
                _pattern(
                    r"\b(?:we|us|\w+)\s+(?:do|does|will|have|has)\s*(?:not|n['’]t|never)\s+"
                    r"(?:\w+[\s,]+){0,4}?(?:sell|sold|rent)\b"
                    r"[^.;]{0,60}\b(?:data|information|details)\b"
                    r"|\b(?:we|us)\s+(?:will\s+)?never\s+(?:\w+\s+){0,2}(?:sell|sold)\b"
                    r"[^.;]{0,60}\b(?:data|information|details)\b"
                ),
                _pattern(
                    rf"{_CHILD}|\b(?:sell|sold|rent)\b[^.]{{0,70}}\b(?:except|unless|without|other\s+than)\b"
                    r"|^[^.]{0,60}\b(?:except|unless)\b|\bhowever\b"
                    r"|\bsensitive\b|\bactual\s+knowledge\b|\byou\s+(?:do|will|may)\b|\bbiometric"
                    r"|\bphone\b|\bSMS\b|\bfor\s+money|\bmonetary|\bhealth\b|\bto\s+advertisers"
                ),
            ),
            Reading(
                WATCH,
                "Says it may sell or share your data, as the law defines it",
                _pattern(
                    r"\bwe\s+(?:may\s+|also\s+)*(?:[\"“]?(?:sell|sold)[\"”]?)\b"
                    r"[^.;]{0,90}\b(?:data|information)\b"
                    r"|\b(?:may|might|could)\s+be\s+(?:considered|deemed|regarded)\s+(?:as\s+)?"
                    r"(?:an?\s+|to\s+be\s+(?:an?\s+)?)?[\"“]?(?:sale|sell|selling|sold)\b"
                ),
                _pattern(
                    rf"\bnot\b|n['’]t\b|\bnever\b|\bbusiness\s+(?:or|to)\b|{_CHILD}|\bif\s+we\b"
                ),
            ),
        ),
        skip=_pattern(
            r"\b(?:you|user)\b[^.]{0,60}\bnot\b|\bnot\s+(?:share|sell)\s+or\s+(?:transfer|share)"
            r"|\byour\s+(?:account|password)\b"
        ),
    ),
    Matter(
        "ai",
        "Do they use your data or content to train AI?",
        "Text, pictures or messages used for training usually cannot be taken back out.",
        _pattern(
            r"\b(?:AI|artificial\s+intelligence|machine[\s-]+learning|language\s+models?)\b"
            r"|\btrain\w*\b[^.]{0,60}\bmodels?\b"
        ),
        _pattern(r"\b(?:ai|a\.i\.|train\w*|machine\ learning|artificial|chat\s*gpt|llms?)\b"),
        judged=True,
    ),
    Matter(
        "license",
        "What can they do with what you post?",
        "A broad licence lets a company reuse your posts and pictures without paying you.",
        _pattern(
            r"\b(?:your|user|users['’]|submitted|uploaded)\s+(?:\w+\s+){0,2}"
            r"(?:content|contributions?|submissions?|posts?|photos?|videos?|materials?|input)\b"
            r"[^.]{0,300}\b(?:licen[cs]e|own(?:ership|s)?|royalty)"
            r"|\b(?:licen[cs]e|own(?:ership|s)?|royalty|rights)\b[^.]{0,300}"
            r"\b(?:your|user)\s+(?:\w+\s+){0,2}"
            r"(?:content|contributions?|submissions?|posts?|photos?|videos?|materials?|input)\b"
        ),
        _pattern(
            r"\bcopyright\b|\blicen[cs]e\b"
            r"|\b(?:use|using|do\ with|reuse|publish)\b.*\bmy\b.*"
            r"\b(?:post\w*|photos?|pictures?|videos?|content|images?|uploads?|songs?|work|art)\b"
        ),
        (
            Reading(
                WATCH,
                "You give them a free licence to use what you post",
                _pattern(
                    r"\b(?:you|user)\s+(?:hereby\s+|also\s+|automatically\s+)*(?:grant|give|provide)s?\b"
                    r"[^.]{0,200}\b(?:royalty[\s-]*free|worldwide|perpetual|irrevocable"
                    r"|sub-?licens\w+|transferable)\b"
                ),
                _pattern(
                    r"\bwe\s+(?:hereby\s+)?grant\s+you|\bfeedback\b|\bsuggestions\b"
                    r"|\bgrant\s+(?:other|each|every|all)\b"
                ),
            ),
        ),
    ),
    Matter(
        "disputes",
        "Can you take them to court?",
        "Arbitration replaces a judge with a private process. Without class actions, people with "
        "the same small loss cannot join forces.",
        _pattern(r"\barbitrat|\bclass[\s-]+action|\bcourts?\b|\bjury\b|\blawsuit"),
        _pattern(
            r"\bsu(?:e|ing)\b|\blawsuit|\bcourts?\b|\barbitrat|\bclass\ action|\bdisputes?\b"
            r"|\blegal\ action|\bjury\b|\btake\ them\ to\b"
        ),
        (
            Reading(
                WATCH,
                "You give up class actions",
                _pattern(
                    r"\bwaiv\w+\b[^.]{0,160}\bclass\b|\bclass[\s-]+action\s+waiver"
                    r"|\b(?:not|n['’]t|no|neither)\b[^.]{0,140}\bclass(?:[\s-]+wide)?"
                    r"(?:,|\s+or|\s+action|\s+and|\s+arbitration|\s+proceeding|\s+member)"
                    r"|\bonly\b[^.]{0,80}\bindividual\s+(?:capacity|basis)"
                ),
                _pattern(
                    r"\bopt(?:ed|ing)?[\s-]*out\b|\bif\s+(?:this|the|any)\b[^.]{0,60}\bwaiver"
                    r"|\bnot\s+(?:apply|affect|waive|prevent|enforceable)\b|\benforceability\b"
                ),
            ),
            Reading(
                WATCH,
                "Disputes go to arbitration instead of a court",
                _pattern(
                    r"\b(?:shall|will|must|agree\w*|be)\b[^.]{0,160}\b(?:resolved|settled|decided"
                    r"|determined|arbitrate[d]?|submit\w*)\b[^.]{0,120}\barbitrat"
                    r"|\bagree\s+to\s+(?:\w+\s+){0,3}arbitrat"
                ),
                _pattern(
                    r"\bopt(?:ed|ing)?[\s-]*out\b|\bnot\s+(?:be\s+)?(?:subject|apply|required)"
                    r"|\bmay\s+(?:choose|elect)|\bthe\s+arbitrator\s+(?:will|shall|must|may)"
                ),
            ),
        ),
    ),
    Matter(
        "termination",
        "Can they close or suspend your account?",
        "You can lose access to your files, contacts or purchases along with the account.",
        _pattern(
            r"\b(?:terminat|suspen|disabl|deactivat|ban\b|cancel|clos(?:e|ing))\w*"
            r"[^.]{0,120}\b(?:account|access|service|use)"
        ),
        _pattern(
            r"\bban(?:ned|s|ning)?\b|\bsuspen\w+|\bterminat\w+|\bkick\w*|\bblock(?:ed)?\b"
            r"|\b(?:they|it)\b[^?]{0,20}\b(?:clos\w+|delet\w+|remov\w+|disabl\w+|lock\w*|freez\w+)\b"
            r"[^?]{0,20}\b(?:account|channel|profile|page|me|money|funds|crypto\w*|balance)\b"
            r"|\blose\b.*\baccount"
        ),
        (
            Reading(
                WATCH,
                "They can close your account without a reason or without notice",
                _pattern(
                    r"\b(?:we|us|our|\w+)\s+(?:\w+\s+){0,6}?(?:may|can|reserves?\s+the\s+right)\b"
                    r"[^.]{0,160}\b(?:terminat|suspen|disabl|deactivat|cancel)\w*"
                    r"[^.]{0,260}\b(?:any\s+(?:or\s+no\s+)?reason|no\s+reason|without\s+"
                    r"(?:any\s+|prior\s+|advance\s+)*(?:notice|cause|reason)|sole\s+discretion)"
                ),
                _pattern(
                    r"\byou\s+(?:may|can)\s+(?:\w+\s+){0,3}(?:terminat|cancel|deactivat)"
                    r"|\bnot\s+(?:\w+\s+){0,2}(?:terminat|suspen)|\bpromotion|\boffers?\b"
                ),
            ),
        ),
        skip=_pattern(
            r"\byou\s+(?:may|can)\s+(?:\w+\s+){0,2}(?:cancel|terminat|clos|delet|deactivat)"
            r"|\bhow\s+to\s+(?:cancel|terminat|clos|delet)|\bappeal"
            r"|\b(?:if|when)\s+you\s+(?:\w+\s+){0,4}(?:cancel|terminat|clos|delet|deactivat)"
            r"|\basked\s+us\s+to\b|\byou\s+can\s+also\b"
        ),
    ),
    Matter(
        "changes",
        "Can they change the terms after you agree?",
        "If using the service counts as agreement, new rules can bind you before you read them.",
        _pattern(
            r"\b(?:chang|modif|updat|revis|amend)\w*\b[^.]{0,120}"
            r"\b(?:terms|agreement|policy|statement|notice)\b"
            r"|\b(?:terms|agreement|policy|statement)\b[^.]{0,80}\b(?:chang|modif|updat|revis|amend)"
        ),
        _pattern(
            r"\b(?:chang|updat|modif|amend)\w*\b.*\b(?:terms|policy|rules|agreement|conditions)\b"
            r"|\b(?:terms|policy|rules|agreement)\b.*\b(?:chang|updat|modif)\w*"
        ),
        (
            Reading(
                WATCH,
                "Keeping on using it counts as agreeing to new terms",
                _pattern(
                    r"\b(?:continu\w+\s+(?:to\s+)?(?:us|access)\w*|(?:use|using|access\w*)\b[^.]{0,80}"
                    r"\bafter)\b[^.]{0,200}\b(?:accept|agree|consent|constitut|bound|acknowledg)\w*"
                ),
                _pattern(r"\bdo(?:es)?\s+not\s+constitute|\bcookie|\bhope\b|\bUser\s+Content\b"),
            ),
            Reading(
                GOOD,
                "They promise to tell you before a change",
                _pattern(
                    r"\bwe(?:\s+will|['’]ll)\s+(?:\w+\s+){0,3}(?:notif|tell|inform|give\s+you|"
                    r"provide\s+(?:you|\w+\s+notice)|let\s+you\s+know)\w*[^.]{0,140}"
                    r"\b(?:before|in\s+advance|prior|days)\b"
                ),
                _pattern(r"\bprice|\bsubscription\s+(?:plan|fee)|\bunless\b|\bif\s+required"),
            ),
        ),
        skip=_pattern(r"\barbitrat|\bprices?\b|\bfees?\b"),
    ),
    Matter(
        "refunds",
        "Can you get your money back?",
        "Many subscriptions keep the full price when you cancel in the middle of a period.",
        _pattern(r"\brefund|\breimburs|\bmoney[\s-]+back"),
        _pattern(r"\brefund\w*|\bmoney\ back|\breimburs|\breturn\w*\b.*\b(?:money|order|item)"),
        (
            Reading(
                WATCH,
                "Some or all payments are not refunded",
                _pattern(
                    r"\bnon[\s-]*refundable|\bno\s+refunds?\b|\bnot\s+(?:be\s+)?refund"
                    r"|\bnot\s+(?:\w+\s+){0,4}(?:provide|offer|entitled|issue|receive|give)\b"
                    r"[^.]{0,60}\brefunds?"
                ),
                _pattern(r"\badverti[sz]|\bbitcoin|\bcrypto|\bgas\s+fee|\bgift\s+cards?\b"),
            ),
        ),
    ),
    Matter(
        "renewal",
        "Does a subscription renew by itself, and can the price go up?",
        "A trial or a plan that renews by itself keeps charging you until you cancel it.",
        _pattern(
            r"\b(?:auto(?:matic(?:ally)?)?)[\s-]*(?:renew|bill|charg)|\brecurring\b"
            r"|\b(?:chang|increas|adjust|modif)\w*\b[^.]{0,60}\b(?:price|pricing|fees?)\b"
            r"|\brenew"
        ),
        _pattern(
            r"\brenew\w*|\bsubscription|\bauto[\s-]*(?:renew|pay|charge)|\bfree\ trial"
            r"|\bpric(?:e|es|ing)\b|\bcharg(?:e|ed|es)\b"
        ),
        (
            Reading(
                WATCH,
                "Renews and charges you until you cancel",
                _pattern(
                    r"\bautomatically\s+(?:be\s+)?(?:renew|charge)|\bauto[\s-]*renew(?:s|ed|ing)\b"
                    r"|\bautomatic\s+renewal"
                    r"|\brenew\w*\s+(?:\w+\s+){0,3}automatic"
                    r"|\b(?:continue|recurring)\b[^.]{0,120}\buntil\b[^.]{0,40}\bcancel"
                ),
                _pattern(
                    r"\bdomain|\bthis\s+(?:agreement|DPA)\b|\bnot\s+(?:\w+\s+)?auto|\bturn\w*\s+off"
                    r"|\bwe\s+(?:may\s+)?(?:receive|collect)"
                ),
            ),
            Reading(
                WATCH,
                "They can change the price",
                _pattern(
                    r"\b(?:we|us|\w+)\s+(?:may|can|reserves?\s+the\s+right\s+to)\s+(?:\w+\s+){0,6}?"
                    r"(?:chang|increas|adjust|modif)\w*\b[^.]{0,50}\b(?:price|prices|pricing|fees?)\b"
                ),
                _pattern(r"\bnot\b"),
            ),
        ),
    ),
    Matter(
        "liability",
        "What if they cause you a loss?",
        "A cap on liability limits what you can get back, whatever the damage was.",
        _pattern(r"\bliab(?:le|ility)\b|\bas[\s-]+is\b"),
        _pattern(
            r"\bliab\w+|\bresponsible\b|\bcompensat\w+|\bdamages?\b|\bgo(?:es)?\ wrong"
            r"|\blos[se]\w*\b.*\bmoney\b"
        ),
        (
            Reading(
                WATCH,
                "What they owe you is capped",
                _pattern(
                    r"\bliability\b[^.]{0,260}\b(?:not\s+exceed|limited\s+to|no\s+more\s+than"
                    r"|exceed\s+the)\b[^.]{0,260}(?:\$|€|£|USD|\bdollars?\b|\bamounts?\b|\bpaid\b|\bfees\b)"
                    r"|\b(?:not\s+exceed|greater\s+of)\b[^.]{0,160}(?:\$|€|£|USD|\bpaid\b)"
                ),
                _pattern(
                    r"\byour\s+(?:total\s+)?liability|\barbitrat|\bunauthori[sz]ed\s+(?:charge|trans)"
                ),
            ),
        ),
    ),
    Matter(
        "retention",
        "How long do they keep your data, and can you delete it?",
        "Deleting an account often does not delete everything at once.",
        _pattern(
            r"\b(?:retain|retention|keep|store|delet|eras)\w*\b[^.]{0,120}"
            r"\b(?:data|information|account|content|long|days|years|months)\b"
        ),
        _pattern(
            r"\bhow\ long\b.*\b(?:data|info\w*|keep|store|retain)|\b(?:retain|retention|keep)\b"
            r"|\bdelet\w+|\beras\w+|\bafter\ i\ (?:leave|close|cancel)"
        ),
        (
            Reading(
                NOTE,
                "Sets a time limit for some of your data",
                _pattern(
                    r"\b(?:retain|keep|kept|delet|eras|stor|remov|anonymi)\w*\b[^.]{0,200}"
                    r"\b(?:\d{1,3}|thirty|ninety|sixty)\s*\)?[\s-]*(?:calendar\s+|business\s+)?"
                    r"(?:days?|months?|years?)\b"
                ),
                _pattern(
                    rf"{_CHILD}|\brespond|\bcookies?\b|\bopt\b|\byou\s+(?:must|shall|agree)\b|\bappeal|\b1[2-8]\s+years"
                ),
            ),
            Reading(
                WATCH,
                "No fixed limit: as long as they need it",
                _pattern(
                    r"\b(?:retain|keep|store)\w*\b[^.]{0,160}\b(?:as\s+long\s+as|for\s+the\s+period"
                    r"|for\s+so\s+long\s+as|only\s+for\s+as\s+long)\b"
                ),
                _pattern(r"\bcookies?\b"),
            ),
        ),
    ),
    Matter(
        "ads",
        "Do they track you to show you ads?",
        "Tracking can follow you to other sites and apps, not only this one.",
        _pattern(r"\b(?:ads?|advertis\w+|advertisements?)\b"),
        _pattern(r"\b(?:ads?|advert\w*|track\w*|cookies?|marketing)\b(?!\s*-?block)"),
        (
            Reading(
                WATCH,
                "Your data is used for personalised ads",
                _pattern(
                    r"\b(?:we|us|partners|third\s+parties)\b[^.]{0,200}\b(?:personali[sz]ed|targeted|"
                    r"tailored|relevant|interest-based|customi[sz]ed|personali[sz]e|target|tailor)\b"
                    r"[^.]{0,60}\b(?:ads?|advertising|advertisements?)\b"
                ),
                _pattern(rf"\bnot\b|n['’]t\b|\bopt\b|{_CHILD}|\bnever\b|\bno\b|\byou\s+can\b"),
            ),
        ),
    ),
    Matter(
        "age",
        "How old do you have to be?",
        "An account opened below the minimum age can be closed, with everything in it.",
        _pattern(r"\b(?:age|years\s+old|years\s+of\s+age|under\s+1[3-8]|minors?)\b"),
        _pattern(
            r"\bhow\ old|\bage\b|\bminors?\b|\bunder\ ?1\d|\b(?:kids?|child|children|teen\w*)\b"
            r"|\b1\d\ years"
        ),
        (
            Reading(
                NOTE,
                "Sets a minimum age",
                _pattern(
                    r"\b(?:at\s+least|over|under|older\s+than|younger\s+than|below|minimum)\b"
                    r"[^.]{0,50}\b(?:1[3-9]|2[01]|thirteen|sixteen|eighteen)\b"
                    r"|\b(?:1[3-9]|2[01]|thirteen|sixteen|eighteen)\b[^.]{0,25}\b(?:years|or\s+older)"
                ),
                _pattern(r"\b(?:sell|sells|selling|sold|sale|sharing)\b"),
            ),
        ),
    ),
    Matter(
        "authorities",
        "Do they give your data to the police or the government?",
        "Some companies wait for a court order. Others share data when they think it is right.",
        _pattern(
            r"\b(?:law\s+enforcement|government\s+(?:\w+\s+)?(?:authorit|agenc|request|bod)\w*"
            r"|governmental|police|subpoena|court\s+order|legal\s+process|public\s+authorit\w+)\b"
        ),
        _pattern(
            r"\bpolice|\bgovernment|\blaw\ enforcement|\bauthorit\w+|\bsubpoena|\bfbi\b|\bwarrant"
        ),
    ),
    Matter(
        "ownership",
        "Do you own the content that you post or create?",
        "You can own something and still have given the company wide rights to use it.",
        _pattern(
            r"\b(?:own|owns|owned|ownership|retain\w*|belongs?)\b[^.]{0,120}"
            r"\b(?:content|posts?|submissions?|materials?|output|assets|images|videos|photos|work)\b"
            r"|\b(?:content|posts?|output|assets|images|videos|photos)\b[^.]{0,80}"
            r"\b(?:yours|owned|belongs?|ownership)\b"
        ),
        _pattern(r"\bown(?:s|ed|er|ership)?\b|\bbelongs?\b"),
        (
            Reading(
                GOOD,
                "What you post or create stays yours",
                _pattern(
                    r"\byou\s+(?:\([a-z]\)\s+|also\s+|still\s+|will\s+|always\s+)*(?:own|retain|keep)\b"
                    r"[^.]{0,120}\b(?:content|posts?|submissions?|output|assets|images|rights|own\w*)\b"
                    r"|\b(?:is|are|remains?|stays?)\s+yours\b|\bwe\s+(?:do\s+not|don['’]t)\s+claim\b"
                ),
                _pattern(r"\bmust\s+own|\bthat\s+you\s+(?:own|have)|\bnot\s+own"),
            ),
        ),
        featured=False,
    ),
    Matter(
        "cancel",
        "How do you cancel a subscription?",
        "Deleting the app usually does not stop the payments.",
        _pattern(r"\bcancel\w*"),
        _pattern(r"\bcancel\w*|\bunsubscribe|\bstop\ paying"),
        skip=_pattern(r"\bwe\s+(?:may|can|reserve)|\badverti|\bhost\b"),
        featured=False,
    ),
    Matter(
        "security",
        "What happens if someone gets into your account without permission?",
        "Some companies hold you responsible for everything that is done with your account.",
        _pattern(
            r"\bunauthori[sz]ed\b|\bcompromised\b|\bsecurity\s+(?:breach|incident)"
            r"|\bresponsible\s+for\b[^.]{0,80}\b(?:account|password)|\bstolen\b"
        ),
        _pattern(r"\bhack\w*|\bstolen|\bstole|\bbreach\w*|\bbroke\ into|\bleak\w*|\bunauthori"),
        featured=False,
    ),
)

# What FinePrint's network reads in a clause about training, most telling first. A clause that
# forbids the reader to train AI says nothing about the reader's own data, so it is left out.
AI_READINGS = {
    "permits": Reading(WATCH, "Says it may train AI on your data or content", _pattern(r".")),
    "denies": Reading(GOOD, "Rules out some or all AI training on your data", _pattern(r".")),
    "choice": Reading(NOTE, "Gives you a choice about AI training", _pattern(r".")),
}

MINIMUM = -4.0  # a clause that the cross-encoder scores lower is not about the question
READING_BONUS = 6.0  # a clause that settles the question beats one that only mentions it
SHORTLIST = 12


@dataclass(frozen=True, slots=True)
class Finding:
    """The clause that best answers one matter."""

    matter: Matter
    passage: Passage
    reading: Reading | None
    score: float

    @property
    def level(self) -> str:
        return self.reading.level if self.reading else NOTE

    def as_dict(self) -> dict:
        return {
            "name": self.matter.name,
            "question": self.matter.question,
            "why": self.matter.why,
            "level": self.level,
            "says": self.reading.says if self.reading else "",
            "doc": self.passage.doc,
            "heading": self.passage.clause.heading,
            "lead_in": self.passage.clause.lead_in,
            "text": self.passage.clause.text,
        }


# Scores pairs of question and clause. Higher is a better answer; the scale is the network's logit.
Ranker = Callable[[Sequence[tuple[str, str]]], np.ndarray]
# Says which of AI_NOTES each clause states.
Judge = Callable[[Sequence[Passage]], list[tuple[str, ...]]]


def ai_judge(reader: Reader) -> Judge:
    """FinePrint's own network, asked what a clause says about AI training."""

    def judge(passages: Sequence[Passage]) -> list[tuple[str, ...]]:
        result: list[tuple[str, ...]] = [()] * len(passages)
        rows = [
            row
            for row, passage in enumerate(passages)
            if may_be_about_training(passage.clause.text, passage.clause.lead_in)
        ]
        if rows:
            found = reader.read_ai(
                [
                    with_lead_in(passages[row].clause.text, passages[row].clause.lead_in)
                    for row in rows
                ]
            )
            limits = [reader.thresholds[name] for name in AI]
            for row, scores in zip(rows, found, strict=True):
                result[row] = tuple(
                    name.removeprefix("ai:")
                    for name, score, limit in zip(AI, scores, limits, strict=True)
                    if score >= limit
                )
        return result

    return judge


def shortlist(
    library: Library, matter: Matter, judge: Judge
) -> list[tuple[Passage, Reading | None]]:
    """The clauses worth reading closely: those with a verdict first, then the best matches."""
    place = {id(p): at for at, p in enumerate(library.search(matter.question, None))}
    about = [passage for passage in library.passages if matter.cue.search(passage.clause.display)]
    if matter.skip:
        about = [passage for passage in about if not matter.skip.search(passage.clause.display)]
    about.sort(key=lambda passage: place.get(id(passage), len(place)))
    if matter.judged:
        about = about[:SHORTLIST]
        judged = [
            (passage, next((AI_READINGS[name] for name in AI_READINGS if name in names), None))
            for passage, names in zip(about, judge(about), strict=True)
            if "restricts" not in names
        ]
    else:
        judged = [(passage, matter.reading(passage.clause.display)) for passage in about]
    return sorted(judged, key=lambda pair: pair[1] is None)[:SHORTLIST]


def find_matters(library: Library, rank: Ranker, judge: Judge) -> list[Finding]:
    """What the documents say about each matter. Warnings come first, then the order of MATTERS."""
    lists = [(matter, shortlist(library, matter, judge)) for matter in MATTERS if matter.featured]
    pairs = [(matter.question, passage.read) for matter, found in lists for passage, _ in found]
    scores = iter(np.asarray(rank(pairs)).tolist() if pairs else [])
    result = []
    for matter, found in lists:
        best = None
        for passage, reading in found:
            score = next(scores)
            if not reading and score < MINIMUM:
                continue
            score += READING_BONUS if reading else 0
            if best is None or score > best.score:
                best = Finding(matter, passage, reading, score)
        if best:
            result.append(best)
    return sorted(result, key=lambda found: LEVELS.index(found.level))
