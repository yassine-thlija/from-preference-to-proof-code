import csv
from pathlib import Path

input_csv = "path/to/glannon_dataset.csv"

input_path = Path(input_csv)
output_path = input_path.parent / "glannon_bad_rows_report.csv"

bad_rows = []

with input_path.open("r", encoding="utf-8", newline="") as infile:
    header_line = infile.readline()
    if not header_line:
        raise ValueError(f"Input CSV is empty: {input_path}")

    try:
        header_fields = next(csv.reader([header_line], strict=True))
    except csv.Error as exc:
        raise ValueError(f"Header row is malformed: {exc}") from exc

    expected_fields = len(header_fields)

    for line_number, raw_line in enumerate(infile, start=2):
        if not raw_line.strip():
            bad_rows.append(
                {
                    "line_number": line_number,
                    "reason": "empty_line",
                    "details": "Line is empty or whitespace.",
                    "field_count": 0,
                    "expected_field_count": expected_fields,
                    "row_preview": "",
                }
            )
            continue

        try:
            row_fields = next(csv.reader([raw_line], strict=True))
        except csv.Error as exc:
            bad_rows.append(
                {
                    "line_number": line_number,
                    "reason": "parse_error",
                    "details": str(exc),
                    "field_count": "",
                    "expected_field_count": expected_fields,
                    "row_preview": raw_line.strip()[:200],
                }
            )
            continue

        field_count = len(row_fields)
        if field_count != expected_fields:
            # Common formatting issue: a space before quoted fields (`, "value"`).
            # With strict/default parsing this causes quote chars to be treated as
            # literal text, so commas inside the value split the row.
            alt_fields = next(
                csv.reader([raw_line], strict=True, skipinitialspace=True)
            )
            if len(alt_fields) == expected_fields:
                reason = "space_before_quote_after_delimiter"
                details = (
                    "Row parses correctly only when skipping spaces after delimiters. "
                    "It uses `, \"...\"` instead of `,\"...\"`."
                )
            else:
                reason = "field_count_mismatch"
                details = f"Expected {expected_fields} fields but found {field_count}."

            bad_rows.append(
                {
                    "line_number": line_number,
                    "reason": reason,
                    "details": details,
                    "field_count": field_count,
                    "expected_field_count": expected_fields,
                    "row_preview": raw_line.strip()[:200],
                }
            )

with output_path.open("w", encoding="utf-8", newline="") as outfile:
    writer = csv.DictWriter(
        outfile,
        fieldnames=[
            "line_number",
            "reason",
            "details",
            "field_count",
            "expected_field_count",
            "row_preview",
        ],
    )
    writer.writeheader()
    writer.writerows(bad_rows)

print(f"Scanned: {input_path}")
print(f"Expected columns: {expected_fields}")
print(f"Bad rows found: {len(bad_rows)}")
print(f"Report saved to: {output_path}")
