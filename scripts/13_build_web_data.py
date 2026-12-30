"""Write the three small JSON files behind the web demo.

    python scripts/13_build_web_data.py --data data

* explorer.json: recent updates of well-known documents, with some edits of each group
* findings.json: the numbers behind the charts
* sample.json: the two example texts for the "Compare" box
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from fineprint.diffing import Span, gap_after, word_diff
from fineprint.engine import AI_NOTES
from fineprint.outputs import MATERIAL, POSSIBLE
from fineprint.scorer import Scorer

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "src" / "fineprint" / "web" / "data"
SERVICES = (ROOT / "data" / "explorer_services.txt").read_text("utf-8").split("\n")
TYPES = ("Terms of Service", "Privacy Policy")
UPDATES, WORDS = 10, 26
SHOWN = 6, 2, 2  # edits per update that change the meaning, that might, and that keep it
_ABOUT_AI = re.compile(r"\btrain|\bAI\b|artificial|machine|\bLLM", re.I)

NAMES = {
    "FinePrint": "FinePrint",
    "TF-IDF + logistic regression": "TF-IDF + logistic regression",
    "Entailment, nli-deberta-v3-small": "Entailment, DeBERTa small",
    "Entailment, nli-deberta-v3-xsmall": "Entailment, DeBERTa xsmall",
    "Embeddings, bge-small-en-v1.5": "Embeddings, bge-small",
    "Embeddings, all-MiniLM-L6-v2": "Embeddings, MiniLM",
    "Edit distance": "Edit distance",
    "Legal keywords": "Legal keywords",
    "Length of the clause": "Length of the clause",
}
AI_LINES = (
    ("permits", "May train AI on people's data", "may train on people's data"),
    ("restricts", "Forbids others to train AI on its service", "forbid others to train"),
    ("denies", "Rules out training for some data or customers", "rule out some training"),
)

EXAMPLE = ("Zoom", "Terms of Service", "2026-12-08")
EXAMPLE_WORDS = "unless authorized through your account settings"
EXAMPLE_NOTE = (
    "Zoom explains this in the update notes on the same page: customers of two of its products "
    "will get a setting that lets their data be used to improve Zoom's own AI models."
)


def shorten(spans: list[Span], limit: int = WORDS) -> list[list[str]]:
    """Trim long runs so the page stays small. Changed words keep more room than unchanged ones."""
    result = []
    for place, span in enumerate(spans):
        words = span.text.split()
        room = limit if span.op == "same" else 3 * limit
        if len(words) > room:
            half = room // 2
            if span.op != "same" or place == len(spans) - 1:
                words = [*words[:room], "…"]
            elif place == 0:
                words = ["…", *words[-room:]]
            else:
                words = [*words[:half], "…", *words[-half:]]
        result.append([span.op, " ".join(words) + gap_after(spans, place)])
    return result


def day(seconds: int) -> str:
    return pd.Timestamp(seconds, unit="s").strftime("%Y-%m-%d")


def edit_card(row: dict, topics: list[str], limits: dict[str, float]) -> dict:
    """One edit as the page draws it."""
    if row["kind"] == "modified":
        spans = word_diff(row["old"], row["new"])
    else:
        spans = [Span("ins", row["new"])] if row["new"] else [Span("del", row["old"])]
    found = sorted(
        (name for name in topics if row[name] >= limits[name]), key=lambda name: -row[name]
    )
    return {
        "kind": row["kind"],
        "heading": row["heading"],
        "lead_in": " ".join(row["lead_in"].split()[-WORDS:]),
        "spans": shorten(spans),
        "material": round(float(row[MATERIAL]), 3),
        "topics": [name.removeprefix("topic:") for name in found[:2]],
        "ai": [name for name in AI_NOTES if row[f"ai:{name}"] >= limits[f"ai:{name}"]],
    }


def explorer(data: Path, limits: dict[str, float]) -> dict:
    documents = pd.read_parquet(data / "documents.parquet")
    chosen = documents[documents.service.isin(SERVICES) & documents.doc_type.isin(TYPES)]
    chosen = chosen[chosen.durable_steps >= 4].sort_values("versions", ascending=False)
    chosen = chosen.drop_duplicates(["service", "doc_type"])
    edits = pd.read_parquet(data / "edits.parquet", filters=[("doc_id", "in", [*chosen.doc_id])])
    edits = edits.merge(pd.read_parquet(data / "edit_scores.parquet"), on="edit_id")
    dated = pd.read_parquet(data / "dated_updates.parquet")
    silent = set(zip(dated.doc_id[dated.silent], dated.step[dated.silent], strict=True))
    topics = [name for name in edits if name.startswith("topic:")]

    result = []
    for doc in chosen.sort_values(["service", "doc_type"]).itertuples():
        steps = edits[edits.doc_id == doc.doc_id].groupby("step")
        updates = []
        for step, group in sorted(steps, key=lambda item: -item[0])[:UPDATES]:
            group = group.sort_values(MATERIAL, ascending=False)
            hot = group[MATERIAL] >= limits[MATERIAL]
            possible = ~hot & (group[MATERIAL] >= limits[POSSIBLE])
            parts = (hot, possible, ~hot & ~possible)
            top = pd.concat(group[part].head(size) for part, size in zip(parts, SHOWN, strict=True))
            shown = [edit_card(row, topics, limits) for row in top.to_dict("records")]
            updates.append(
                {
                    "date": day(group.time_new.iloc[0]),
                    "total": len(group),
                    "material": int(hot.sum()),
                    "possible": int(possible.sum()),
                    "silent": (doc.doc_id, step) in silent,
                    "edits": shown,
                }
            )
        if updates:
            is_example = (doc.service, doc.doc_type) == EXAMPLE[:2]
            result.append(
                {
                    "id": doc.doc_id,
                    "service": doc.service,
                    "type": doc.doc_type,
                    "versions": int(doc.versions),
                    "first": day(doc.first_time),
                    "last": day(doc.last_time),
                    "updates_total": int(steps.ngroups),
                    **({"start": True, "open": 0} if is_example else {}),
                    "updates": updates,
                }
            )
    return {"limits": {name: limits[name] for name in (MATERIAL, POSSIBLE)}, "docs": result}


# --------------------------------------------------------------------------------------------
# The opening example and the charts
# --------------------------------------------------------------------------------------------


def opening(data: Path, corpus: dict) -> dict:
    """One real update: the clause that changed its meaning, and the length of every other word."""
    service, doc_type, date = EXAMPLE
    edits = pd.read_parquet(
        data / "edits.parquet", filters=[("service", "==", service), ("doc_type", "==", doc_type)]
    )
    edits = edits[edits.time_new.map(day) == date].reset_index(drop=True)
    place = int(edits.new.str.contains(EXAMPLE_WORDS, regex=False).to_numpy().argmax())
    others = [" ".join((row.new or row.old).split()) for row in edits.itertuples()]
    grey = [
        min(len(word), 14)
        for text in [*others[:place], *others[place + 1 :]]
        for word in text.split()
    ]
    hit = edits.loc[place]
    return {
        "figures": [
            [f"{corpus['versions']:,}", "versions read"],
            [f"{corpus['lasting_updates']:,}", "lasting updates left after removing noise"],
            [
                f"{1 - corpus['updates_with_new_meaning'] / corpus['lasting_updates']:.0%}",
                "of these updates have no clear change in meaning",
            ],
        ],
        "example": {
            "service": service,
            "type": doc_type,
            "date": date,
            "total": len(edits),
            "note": EXAMPLE_NOTE,
            "lines": [
                {"words": grey[:38]},
                {"spans": shorten(word_diff(hit.old, hit.new), 60)},
                {"words": grey[38:120]},
            ],
        },
    }


def excerpt(text: str, limit: int = 48) -> str:
    """The part of a long clause around its first mention of training or AI."""
    words = text.split()
    if len(words) <= limit:
        return text
    hits = (place for place, word in enumerate(words) if _ABOUT_AI.search(word))
    start = max(0, min(next(hits, 0) - limit // 2, len(words) - limit))
    end = start + limit
    return ("… " if start else "") + " ".join(words[start:end]) + (" …" if end < len(words) else "")


def ai_quotes(found: dict[str, list[dict]]) -> list[dict]:
    return [
        {
            "name": name,
            "rows": [
                {
                    "service": row["service"],
                    "type": row["doc_type"],
                    "since": row["since"],
                    "lead_in": " ".join(row["lead_in"].split()[-14:]),
                    "text": excerpt(row["text"]),
                }
                for row in found[key]
            ],
        }
        for key, name, _ in AI_LINES
    ]


def bars(rows: list[dict], value: str) -> list[dict]:
    """Turn a table of methods into bars, best first."""
    result = []
    for row in rows:
        if row["method"] in NAMES:
            found = row[value]
            found = found if isinstance(found, dict) else {"value": found}
            ours = row["method"] == "FinePrint"
            result.append({"name": NAMES[row["method"]], "ours": ours, **found})
    return sorted(result, key=lambda bar: -bar["value"])


def charts(metrics: dict, analysis: dict, check: pd.Series) -> dict:
    """`check` holds the verdicts on the silent updates that were read one by one."""
    ai, silent, test = analysis["ai"]["panel"], analysis["silent"], metrics["test"]
    groups = {row["group"]: row for row in metrics["groups"]}
    group_rows = [
        {
            "name": name.capitalize(),
            "ours": name == "changes the meaning",
            "value": row["that_matter"],
            "note": f"{row['edits']:.0%} of all edits are in this group",
        }
        for name, row in groups.items()
    ]
    silent_rows = [
        {"name": name, "ours": name == "All updates", **found}
        for name, found in {"All updates": silent["all"], **silent["by_size"]}.items()
    ]
    top = max(max(ai[name]) for name, _, _ in AI_LINES)
    return {
        "ai": {
            "dates": ai["months"],
            "ticks": [step / 10 for step in range(int(10 * top) + 2)],
            "series": [
                {"name": name, "short": short, "values": ai[key]} for key, name, short in AI_LINES
            ],
            "quotes": ai_quotes(analysis["ai"]["quotes"]),
        },
        "silent": {"rows": silent_rows, "limit": 1.35 * max(row["high"] for row in silent_rows)},
        "groups": {"rows": group_rows, "limit": 1.12},
        "benchmark": {
            "rows": bars(metrics["material"], "average_precision"),
            "limit": 1.1,
            "table": {
                "head": [
                    "Method",
                    "Average precision",
                    "ROC AUC",
                    "Macro F1",
                    "On changed clauses",
                ],
                "rows": [
                    [
                        NAMES[row["method"]],
                        f"{row['average_precision']['value']:.3f}",
                        f"{row['auc']['value']:.3f}",
                        f"{row['macro_f1']:.3f}",
                        f"{row['modified_average_precision']['value']:.3f}",
                    ]
                    for row in metrics["material"]
                ],
            },
        },
        "contrast": {"rows": bars(metrics["contrast"], "ranked_right"), "limit": 1.2},
        "text": {
            "ai-title": (
                f"{ai['permits'][-1]:.0%} of {ai['companies']} tracked companies now say they may "
                f"train AI on people's data, up from {ai['permits'][0]:.0%} in January 2022"
            ),
            "ai-note": (
                "These companies have pages that were recorded since January 2022 and were still "
                "changing after June 2026. A company counts while any of its documents holds such "
                "a clause. A large language model labelled every clause under written rules."
            ),
            "silent-title": (
                f"{silent['all']['value']:.0%} of the updates that change the meaning keep the old "
                "date"
            ),
            "silent-note": (
                f"{silent['all']['updates']:,} updates on pages that show a date. The date counts "
                "as old if it was over a month old when the text changed and was still there a "
                f"month later. A language model read {len(check)} such updates one by one: "
                f"{(check == 'right').sum()} were right, {(check == 'doubtful').sum()} doubtful "
                f"and {(check == 'wrong').sum()} wrong. Lines show 95% ranges."
            ),
            "groups-title": (
                f"{groups['changes the meaning']['that_matter']:.0%} of the edits in the first "
                "group really matter"
            ),
            "groups-note": (
                "FinePrint sorts edits into three groups. The bars show how many edits in each "
                f"group matter, measured on {test['edits']} labelled edits by {test['companies']} "
                "companies that the model never saw."
            ),
            "benchmark-title": "Similarity scores are a poor guide to which edits matter",
            "benchmark-note": (
                f"{test['edits']} labelled edits by {test['companies']} companies that the model "
                "never saw. Higher is better. Lines show 95% ranges."
            ),
            "contrast-note": (
                "60 sentences, each with a harmless rewording and a small real change. The share "
                "where the real change scored higher."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    limits = Scorer().thresholds
    WEB.mkdir(parents=True, exist_ok=True)

    def write(name: str, content: dict) -> None:
        text = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        (WEB / name).write_text(text, encoding="utf-8")
        print(f"{name}: {len(text.encode()) / 1e6:.2f} MB")

    metrics, analysis = (
        json.loads((args.results / name).read_text("utf-8"))
        for name in ("metrics.json", "findings.json")
    )
    lead = opening(args.data, analysis["corpus"])
    check = pd.read_csv(ROOT / "data" / "annotations" / "silent_check.csv").verdict
    write("findings.json", {"lead": lead, **charts(metrics, analysis, check)})
    write("explorer.json", explorer(args.data, limits))
    texts = {name: (ROOT / "examples" / f"{name}.md").read_text("utf-8") for name in ("old", "new")}
    write("sample.json", texts)


if __name__ == "__main__":
    main()
