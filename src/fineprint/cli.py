"""Command line: compare two files, or start the web demo."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from fineprint.diffing import render
from fineprint.engine import AI_NOTES, Report, compare

_BOLD, _DIM, _RED, _GREEN, _RESET = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[0m"


def _paint(text: str, code: str, color: bool) -> str:
    return f"{code}{text}{_RESET}" if color else text


def format_report(report: Report, top: int, everything: bool, color: bool) -> str:
    """Render a report for a terminal."""
    changes = "changes" if len(report.material) == 1 else "change"
    more = f", {len(report.possible)} more might" if report.possible else ""
    lines = [
        f"{len(report.edits)} edits, {len(report.material)} of them {changes} what the text means"
        f"{more} ({report.clauses_old} clauses before, {report.clauses_new} after)."
    ]
    if report.silent:
        lines.append(
            _paint(
                f"Silent edit: the page still says it was updated {report.stated_new}.",
                _BOLD,
                color,
            )
        )
    lines += report.notes
    shown = report.edits if everything else report.material + report.possible
    titles = {
        len(report.material): "Might change the meaning:",
        len(report.material) + len(report.possible): "Keep the meaning:",
    }
    for place, edit in enumerate(shown[:top], 1):
        if place - 1 in titles:
            lines += ["", titles[place - 1]]
        tags = [edit.kind, *edit.topics, *(AI_NOTES[name] for name in edit.ai)]
        title = f"{place}. {edit.material:.2f}  {edit.heading or 'No heading'}"
        lines += ["", _paint(title, _BOLD, color), _paint("   " + " · ".join(tags), _DIM, color)]
        body = render(edit.spans, context=14)
        if color:
            body = body.replace("[-", f"{_RED}[-").replace("-]", f"-]{_RESET}")
            body = body.replace("{+", f"{_GREEN}{{+").replace("+}", f"+}}{_RESET}")
        lines.append(f"   {body}")
    hidden = len(report.edits) - min(len(shown), top)
    if hidden > 0:
        lines += ["", f"{hidden} more edits not shown. Use --all or --top to see them."]
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fineprint", description="Semantic diff for legal texts.")
    commands = parser.add_subparsers(dest="command", required=True)

    diff = commands.add_parser("diff", help="compare two versions of a document")
    diff.add_argument("old", type=Path)
    diff.add_argument("new", type=Path)
    diff.add_argument("--type", default="", help='document type, such as "Privacy Policy"')
    diff.add_argument("--top", type=int, default=20)
    diff.add_argument("--all", action="store_true", help="also show edits that keep the meaning")
    diff.add_argument("--json", action="store_true")

    serve = commands.add_parser("serve", help="start the API and the web demo")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)

    args = parser.parse_args(arguments)
    if args.command == "serve":
        import uvicorn

        uvicorn.run("fineprint.api:app", host=args.host, port=args.port)
        return 0

    try:
        # "utf-8-sig" also accepts files from Windows editors that start with a byte order mark.
        old, new = (path.read_text(encoding="utf-8-sig") for path in (args.old, args.new))
    except OSError as error:
        print(f"Cannot read {error.filename}: {error.strerror}", file=sys.stderr)
        return 2
    except UnicodeDecodeError:
        print("Both files have to be plain text or Markdown in UTF-8.", file=sys.stderr)
        return 2
    report = compare(old, new, args.type)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # some terminals cannot show every character
    if args.json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    else:
        color = sys.stdout.isatty()
        if color and os.name == "nt":
            os.system("")  # makes the older Windows console understand color codes
        print(format_report(report, args.top, args.all, color))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
