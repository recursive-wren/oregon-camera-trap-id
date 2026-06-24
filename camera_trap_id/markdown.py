"""A tiny helper for building markdown tables.

Builds the header, the separator, and the rows from one column list, so the separator
can never drift from the header. Cells are used verbatim; callers format numbers before
passing them in.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from camera_trap_id.metrics import CoveragePoint


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    """Return the lines of a GitHub-flavored markdown table: header, separator, rows."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def coverage_table(curve: list[CoveragePoint]) -> list[str]:
    """Render a coverage-versus-accuracy curve as a markdown table.

    The SpeciesNet evaluation and the regional head both print this same
    "score >= / coverage / accuracy / n" table from a list of CoveragePoints.
    """
    return markdown_table(
        ["score >=", "coverage", "accuracy", "n"],
        ([f"{p.threshold:.2f}", f"{p.coverage:.3f}", f"{p.accuracy:.3f}", str(p.n)] for p in curve),
    )
