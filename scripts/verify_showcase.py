#!/usr/bin/env python3
"""Verify showcase integrity without requiring the competition dataset."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "README.md",
    "TECHNICAL_REPORT.md",
    "MODEL_CARD.md",
    "LICENSE",
    "SHA256SUMS.txt",
    "results/final_result.json",
    "results/selected_candidates.csv",
    "results/validation_summary.csv",
    "results/submission_history_82.csv",
    "submissions/C03_BAYES_SHRINKAGE_PROBIT.csv",
    "submissions/C02_FIXED_QUOTA_GAUSSIAN_PROBIT.csv",
]
SUBMISSIONS = [
    "submissions/C03_BAYES_SHRINKAGE_PROBIT.csv",
    "submissions/C02_FIXED_QUOTA_GAUSSIAN_PROBIT.csv",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    errors: list[str] = []
    for rel in REQUIRED:
        if not (ROOT / rel).is_file():
            errors.append(f"missing required file: {rel}")

    # Verify SHA manifest
    manifest = ROOT / "SHA256SUMS.txt"
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, rel = line.split("  ", 1)
            path = ROOT / rel
            if not path.is_file():
                errors.append(f"manifest missing file: {rel}")
            elif sha256(path) != expected:
                errors.append(f"manifest hash mismatch: {rel}")

    # Verify selected submissions structurally
    for rel in SUBMISSIONS:
        path = ROOT / rel
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header != ["ID", "Target"]:
                errors.append(f"{rel}: invalid header {header}")
                continue
            n = 0
            seen: set[str] = set()
            for row in reader:
                if len(row) != 2:
                    errors.append(f"{rel}: malformed row {n}")
                    break
                n += 1
                ident, target = row
                if ident in seen:
                    errors.append(f"{rel}: duplicate ID {ident}")
                seen.add(ident)
                try:
                    p = float(target)
                except ValueError:
                    errors.append(f"{rel}: non-numeric probability at row {n}")
                    break
                if not math.isfinite(p) or p < 0.0 or p > 1.0:
                    errors.append(f"{rel}: invalid probability at row {n}")
                    break
            if n != 30000:
                errors.append(f"{rel}: expected 30000 rows, got {n}")

    # Verify final result metadata
    fp = ROOT / "results/final_result.json"
    if fp.is_file():
        meta = json.loads(fp.read_text(encoding="utf-8"))
        if meta.get("total_submissions") != 82:
            errors.append("final_result.json: total_submissions != 82")
        if meta.get("final_rank") != 50:
            errors.append("final_result.json: final_rank != 50")

    if errors:
        print("Showcase verification FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("Showcase verification PASSED: files, manifest, submissions, and result metadata are valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
