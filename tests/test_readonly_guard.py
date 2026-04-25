"""Guard test: this project must never mutate anything in S3.

Fails if any source file under src/ invokes a mutating S3 API. Blocks accidental
regressions in later phases.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

FORBIDDEN = [
    r"\bput_object\b",
    r"\bdelete_object\b",
    r"\bdelete_objects\b",
    r"\bcopy_object\b",
    r"\bupload_file\b",
    r"\bupload_fileobj\b",
    r"\bcreate_bucket\b",
    r"\bput_bucket_",
    r"\bdelete_bucket\b",
]

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize("pattern", FORBIDDEN)
def test_no_mutating_s3_calls_in_source(pattern: str) -> None:
    rx = re.compile(pattern)
    offenders: list[str] = []
    for path in SRC_ROOT.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                offenders.append(f"{path.relative_to(SRC_ROOT)}:{lineno}: {line.strip()}")
    assert not offenders, (
        f"Forbidden mutating S3 call matching /{pattern}/ found — this project is read-only:\n"
        + "\n".join(offenders)
    )
