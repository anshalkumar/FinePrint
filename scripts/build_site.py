"""Build the public website: the demo page with FinePrint itself running in the visitor's browser.

    python scripts/update_live.py --out dist/live
    python scripts/build_site.py --live dist/live --out dist/site

Without --live, the page has no company lookup, no chat and no list of new changes.

The result is a folder of static files. It needs no server, so any static host can serve it. The
browser builds of Python, numpy and ONNX Runtime are downloaded once, checked against the hashes
below, and served from the site itself.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from fineprint.ranker import download as download_ranker

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "fineprint"
NPM = "https://registry.npmjs.org"
NUMPY = "numpy-2.6.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl"

PYODIDE = (
    f"{NPM}/pyodide/-/pyodide-314.0.8.tgz",
    "9a52704e0ae5b07aaacb8e4fed9f1658e8024694a078695ea45ac79dee4cefcb",
)
ONNX = (
    f"{NPM}/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz",
    "bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c",
)
NUMPY_WHEEL = (
    f"https://files.pythonhosted.org/packages/03/bb/0b255999cbec85fd50dbfcbc231f2a4c2ad074e5684621e172ecb3740c42/{NUMPY}",
    "25d2d483a1f15de63ea4a840f2ba0995bcf6e752a51394d67d3460632022a7fc",
)
PYODIDE_FILES = (
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "pyodide-lock.json",
    "python_stdlib.zip",
)
ONNX_FILES = (
    "ort.wasm.min.mjs",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
)
# The parts of the package that a comparison needs. The network goes next to them, not inside.
PYTHON_FILES = (
    "__init__.py",
    "ai_clauses.py",
    "align.py",
    "answers.py",
    "browser.py",
    "dates.py",
    "diffing.py",
    "encoding.py",
    "engine.py",
    "matching.py",
    "matters.py",
    "outputs.py",
    "retrieval.py",
    "scorer.py",
    "segment.py",
    "tagger.py",
    "wordpiece.py",
    "model/config.json",
    "model/tags.npz",
    "model/tokenizer.json",
)


def download(source: tuple[str, str]) -> bytes:
    url, wanted = source
    with urllib.request.urlopen(url, timeout=120) as answer:
        content = answer.read()
    found = hashlib.sha256(content).hexdigest()
    if found != wanted:
        raise SystemExit(f"{url} has the hash {found}, not {wanted}.")
    return content


def unpack(archive: bytes, folder: str, names: tuple[str, ...], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as stored:
        for name in names:
            (out / name).write_bytes(stored.extractfile(f"{folder}/{name}").read())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "site")
    parser.add_argument("--live", type=Path, help="the folder that update_live.py wrote")
    args = parser.parse_args()
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(PACKAGE / "web", out)
    for script in ("matching.js", "worker.js"):
        shutil.copy(ROOT / "site" / script, out)

    page = (out / "index.html").read_text(encoding="utf-8")
    if page.count("<body>") != 1:
        raise SystemExit("index.html has no plain <body> tag to mark.")
    page = page.replace("<body>", '<body data-engine="browser">')
    (out / "index.html").write_text(page, encoding="utf-8")

    vendor = out / "vendor"
    unpack(download(PYODIDE), "package", PYODIDE_FILES, vendor / "pyodide")
    unpack(download(ONNX), "package/dist", ONNX_FILES, vendor)
    (vendor / NUMPY).write_bytes(download(NUMPY_WHEEL))
    (vendor / "files.json").write_text(json.dumps({"numpy": NUMPY}), encoding="utf-8")

    if args.live:
        shutil.copytree(args.live, out / "live")

    shutil.copy(PACKAGE / "model" / "model.onnx", out)
    shutil.copy(download_ranker(), out / "answers.onnx")
    with zipfile.ZipFile(out / "fineprint.zip", "w", zipfile.ZIP_DEFLATED) as code:
        for name in PYTHON_FILES:
            code.write(PACKAGE / name, f"fineprint/{name}")
    size = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    print(f"{out}: {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
