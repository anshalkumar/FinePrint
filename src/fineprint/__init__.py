"""FinePrint: find the edits in legal documents that change what they mean."""

from fineprint.engine import Report, ScoredEdit, compare

__version__ = "0.1.0"
__all__ = ["Report", "ScoredEdit", "compare"]
