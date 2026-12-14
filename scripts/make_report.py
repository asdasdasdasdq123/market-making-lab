#!/usr/bin/env python
"""Generate the research report (Markdown + PDF) and all figures from artifacts."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mmlab.reporting.report import generate_report  # noqa: E402


def main() -> int:
    meta = generate_report()
    print(f"Markdown: {meta['markdown']}")
    print(f"PDF:      {meta['pdf']}")
    print(f"Figures:  {len(meta['figures'])}")
    print(f"Words:    {meta['n_words']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
