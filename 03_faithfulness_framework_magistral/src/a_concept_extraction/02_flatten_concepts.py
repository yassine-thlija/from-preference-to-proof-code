import json
import csv
import argparse
from pathlib import Path

MIN_VALUES_REQUIRED = 4
DEFAULT_INPUT = "legal_concepts_json/legal_concepts_magistral.json"
DEFAULT_QUESTIONS = "path/to/questions.csv"
DEFAULT_OUTPUT = "legal_concepts_json/legal_concepts_magistral_flattened.json"

# Titles to remove if they appear anywhere in the title string (checked manually)
BLOCKED_TITLES = [
    "Foundering fathers.",
    "Smith’s amendment.",
    "By the numbers.",
    "Stooges do the math.",
    "Limiting the limits.",
    "Concurrents.",
    "Line-up.",
    "Quasi-distinctions.",
    "Shaffer survivors?",
    "Barely reasonable.",
    "Unnoticed notice.",
    "Dim prospects for partnership.",
    "Plausibility problems.",
    "Fine distinctions.",
    "Triggering Rule 11.",
    "Fighting an uphill battle.",
    "Fudd-ging Rule 11.",
    "Relevance and discretion.",
]


def flatten_inner_dict(inner: dict) -> dict:
    """
    Flatten inner dict so that list values become key_index : value entries.
    Non-primitive list/dict elements are JSON-serialized.
    """
    out = {}
    for k, v in inner.items():
        if isinstance(v, list):
            for i, item in enumerate(v):
                if isinstance(item, (dict, list)):
                    out[f"{k}_{i}"] = json.dumps(item, ensure_ascii=False)
                else:
                    out[f"{k}_{i}"] = item
        else:
            out[k] = v
    return out


def load_questions_map(csv_path: Path) -> dict:
    mapping = {}
    with csv_path.open(newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            title = row.get("Question_Title")
            question = row.get("Question_text") or row.get("question_text")
            intro_text = row.get("Intro_Text") or row.get("intro_text")
            if title:
                mapping[title] = {
                    "ORIGINAL QUESTION": question,
                    "Intro_Text": intro_text,
                }
    return mapping


def title_is_blocklisted(title: str) -> bool:
    """Return True if title *contains* any blocked title substring."""
    lowered = title.lower()
    return any(b.lower() in lowered for b in BLOCKED_TITLES)


def process(input_json_path: Path, questions_csv_path: Path, output_json_path: Path):
    data = json.loads(input_json_path.read_text(encoding='utf-8'))
    questions = load_questions_map(questions_csv_path)

    out = {}
    removed_few_values = []
    removed_blocklist = []

    for top_key, inner in data.items():

        # ------------------------------------
        # RULE 1 — remove if title is blocked
        # ------------------------------------
        if title_is_blocklisted(top_key):
            removed_blocklist.append(top_key)
            continue

        # ------------------------------------
        # Flatten + attach question
        # ------------------------------------
        if isinstance(inner, dict):
            flattened = flatten_inner_dict(inner)
        else:
            flattened = {"value": inner}

        q = questions.get(top_key)
        if isinstance(q, dict):
            if q.get("ORIGINAL QUESTION") is not None:
                flattened["ORIGINAL QUESTION"] = q["ORIGINAL QUESTION"]
            if q.get("Intro_Text") is not None:
                flattened["Intro_Text"] = q["Intro_Text"]

        # ------------------------------------
        # RULE 2 — remove if < MIN_VALUES_REQUIRED
        # ------------------------------------
        non_empty_values = {
            k: v for k, v in flattened.items()
            if v not in (None, "", [], {})
        }

        value_count = len(non_empty_values)

        if value_count < MIN_VALUES_REQUIRED:
            removed_few_values.append((top_key, value_count))
            continue

        out[top_key] = flattened

    # ------------------------------------
    # Write final JSON
    # ------------------------------------
    output_json_path.write_text(
        json.dumps(out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ------------------------------------
    # Report removals
    # ------------------------------------
    if removed_blocklist:
        print("\nRemoved titles due to blocklist rule:")
        for title in removed_blocklist:
            print(f"  - {title}")

    if removed_few_values:
        print("\nRemoved entries with fewer than 5 values:")
        for title, count in removed_few_values:
            print(f"  - {title}  (values = {count})")
    else:
        print("\nNo entries were removed for value-count rule.")

    print(f"\nFinal kept entries: {len(out)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--questions", default=DEFAULT_QUESTIONS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    INPUT_JSON = Path(args.input)
    QUESTIONS_CSV = Path(args.questions)
    OUTPUT_JSON = Path(args.output)

    process(INPUT_JSON, QUESTIONS_CSV, OUTPUT_JSON)

    print(f"\nWrote filtered + flattened JSON to: {OUTPUT_JSON}")
