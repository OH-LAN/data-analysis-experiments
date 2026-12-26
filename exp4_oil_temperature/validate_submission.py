#!/usr/bin/env python3
"""Check the transformer-oil-temperature CSV against its supplied template.

Uses Python's standard library only. This script reads no feature arrays,
does not modify the submission, and cannot estimate hidden-test MAE.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def validate(submission, template):
    submission, template = Path(submission), Path(template)
    expected_header = ["sample_id"] + [f"y_step_{j}" for j in range(1, 97)]
    with template.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        template_header = next(reader)
        template_rows = list(reader)
    if template_header != expected_header:
        raise ValueError("The template's columns do not match the assignment.")
    if len(template_rows) != 3389:
        raise ValueError("The template must contain exactly 3389 data rows.")
    template_ids = [row[0] for row in template_rows]
    if template_ids != [str(i) for i in range(3389)]:
        raise ValueError("The template IDs must be 0 through 3388 in order.")

    # Strict UTF-8 decoding catches accidental locale-specific output encodings.
    # A BOM, if supplied, is accepted as a UTF-8 signature.
    with submission.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, None)
        if header != template_header:
            raise ValueError("CSV header differs from sample_submission.csv.")
        count = 0
        positions = 0
        for count, row in enumerate(reader, start=1):
            if count > 3389:
                raise ValueError("Submission contains more than 3389 data rows.")
            if len(row) != 97:
                raise ValueError(f"Data row {count}: expected 97 columns, got {len(row)}.")
            if row[0] != template_ids[count - 1]:
                raise ValueError(f"Data row {count}: sample_id changed or rows reordered.")
            for step, text in enumerate(row[1:], start=1):
                if not text.strip():
                    raise ValueError(f"Data row {count}, y_step_{step}: empty prediction.")
                try:
                    value = float(text)
                except ValueError as error:
                    raise ValueError(f"Data row {count}, y_step_{step}: invalid number.") from error
                if not math.isfinite(value):
                    raise ValueError(f"Data row {count}, y_step_{step}: NaN or infinity.")
                positions += 1
    if count != 3389 or positions != 325344:
        raise ValueError(f"Expected 3389 rows and 325344 predictions; got {count} and {positions}.")
    return {
        "status": "passed",
        "encoding": "UTF-8",
        "rows": count,
        "columns": len(template_header),
        "finite_predictions": positions,
        "header_and_ids_match_template": True,
        "sha256": hashlib.sha256(submission.read_bytes()).hexdigest(),
        "limitations": "Schema checks cannot verify temperature scale, time alignment, leakage, or hidden-test MAE.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--template", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "sample_submission.csv")
    args = parser.parse_args()
    print(json.dumps(validate(args.submission, args.template), ensure_ascii=False, indent=2))
