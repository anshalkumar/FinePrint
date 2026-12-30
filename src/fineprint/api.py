"""HTTP API and web demo."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fineprint import __version__
from fineprint.engine import compare
from fineprint.scorer import default_scorer

WEB = Path(__file__).parent / "web"
LONGEST = 1_500_000  # characters; the longest recorded page has about 1.2 million

app = FastAPI(title="FinePrint", version=__version__, docs_url="/docs", redoc_url=None)


class DiffRequest(BaseModel):
    old: str = Field(max_length=LONGEST, description="Earlier version, Markdown or plain text")
    new: str = Field(max_length=LONGEST, description="Later version, Markdown or plain text")
    doc_type: str = Field("", max_length=80, examples=["Privacy Policy"])


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "model": default_scorer().config["name"]}


@app.post("/api/diff")
def diff(request: DiffRequest) -> dict:
    """Return every edit between two versions, the ones that change the meaning first."""
    return compare(request.old, request.new, request.doc_type).as_dict()


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(WEB / "index.html")


if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB), name="web")
