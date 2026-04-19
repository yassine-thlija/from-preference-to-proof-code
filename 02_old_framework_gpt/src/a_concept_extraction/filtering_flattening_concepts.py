import json
import csv
from pathlib import Path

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
    """
    Read CSV with fields: Title,Question,... and return map Title -> Question.
    """
    mapping = {}
    with csv_path.open(newline='', encoding='utf-8') as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            title = row.get('Title') or row.get('title')
            question = row.get('Question') or row.get('question')
            if title:
                mapping[title] = question
    return mapping

def process(input_json_path: Path, questions_csv_path: Path, output_json_path: Path):
    data = json.loads(input_json_path.read_text(encoding='utf-8'))
    questions = load_questions_map(questions_csv_path)

    out = {}
    for top_key, inner in data.items():
        if isinstance(inner, dict):
            flattened = flatten_inner_dict(inner)
        else:
            # if inner is not a dict, keep as-is under a default key
            flattened = {'value': inner}

        # attach ORIGINAL QUESTION if we have a matching title
        q = questions.get(top_key)
        if q is not None:
            flattened['ORIGINAL QUESTION'] = q

        out[top_key] = flattened

    output_json_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

if __name__ == "__main__":
    # === Configure paths here (edit these to your actual files) ===
    INPUT_JSON = Path("path/to/input.json")
    QUESTIONS_CSV = Path("path/to/questions.csv")
    OUTPUT_JSON = Path("path/to/output.json")
    # ============================================================

    # Run processing
    process(INPUT_JSON, QUESTIONS_CSV, OUTPUT_JSON)
    print(f"Wrote flattened JSON with ORIGINAL QUESTION fields to: {OUTPUT_JSON}")