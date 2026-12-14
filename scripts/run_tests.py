#!/usr/bin/env python
"""Run pytest and persist a machine-readable test manifest for the dashboard."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "tests"
JUNIT = OUT_DIR / "pytest.xml"
SUMMARY = OUT_DIR / "test_summary.json"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = [sys.executable, "-m", "pytest", str(ROOT / "tests"), "-q",
           f"--junitxml={JUNIT}", "-p", "no:cacheprovider"]
    proc = subprocess.run(cmd, cwd=ROOT)
    duration = time.time() - t0

    tests = []
    totals = {"passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    if JUNIT.exists():
        root = ET.parse(JUNIT).getroot()
        for case in root.iter("testcase"):
            parts = (case.get("classname") or "").split(".")
            module = parts[1] if len(parts) > 1 else (parts[0] or "tests")
            name = case.get("name") or ""
            outcome = "passed"
            duration_ms = float(case.get("time") or 0.0) * 1000.0
            for child in case:
                tag = child.tag
                if tag == "failure":
                    outcome = "failed"
                    break
                if tag == "error":
                    outcome = "error"
                    break
                if tag == "skipped":
                    outcome = "skipped"
                    break
            key = {"passed": "passed", "failed": "failed",
                   "error": "errors", "skipped": "skipped"}[outcome]
            totals[key] += 1
            tests.append({"module": module, "name": name, "outcome": outcome,
                          "duration_ms": round(duration_ms, 1)})

    year = time.strftime("%Y", time.gmtime())
    if JUNIT.exists():
        xml_text = JUNIT.read_text(encoding="utf-8")
        JUNIT.write_text(
            re.sub(r'timestamp="[^"]*"', f'timestamp="{year}"', xml_text, count=1),
            encoding="utf-8",
        )
    summary = {"generated_at": year,
               "duration_s": round(duration, 2), "totals": totals, "tests": tests,
               "returncode": proc.returncode}
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Tests: {totals['passed']} passed, {totals['failed']} failed, "
          f"{totals['skipped']} skipped in {duration:.1f}s")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
