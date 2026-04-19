import json
import os
import re
import csv
from json import JSONDecodeError, JSONDecoder
from openai import OpenAI
from dotenv import load_dotenv

# =========================================================
# INIT
# =========================================================

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
AUX_MODEL = "gpt-4o-mini"
print(f"Using model path: {AUX_MODEL}")
print("Using adapters path: None")


# =========================================================
# ROBUST JSON EXTRACTION
# =========================================================

def extract_json_from_text(text: str):
    text = (text or "").strip()

    if not text:
        raise JSONDecodeError("Empty model output", text, 0)

    try:
        return json.loads(text)
    except JSONDecodeError:
        pass

    try:
        decoder = JSONDecoder()
        obj, _ = decoder.raw_decode(text)
        return obj
    except JSONDecodeError:
        pass

    start = text.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start:i + 1])

    m = re.search(r'(\{.*\})', text, flags=re.DOTALL)
    if m:
        return json.loads(m.group(1))

    raise JSONDecodeError("Could not extract JSON", text, 0)


# =========================================================
# CONCEPT DETECTION
# =========================================================

def detect_implied_concepts(explanation: str, concepts: list):
    concept_list = "\n".join(f"- {c}" for c in concepts)

    instructions = (
        "You are analyzing a legal explanation.\n"
        "Determine which of the following legal concepts are IMPLIED as influencing the answer.\n"
        "A concept counts as implied if the explanation relies on it, discusses it as relevant,\n"
        "or explains why it matters or does not matter.\n\n"
        "Return ONLY valid JSON of the exact form:\n"
        "{ \"implied_concepts\": [\"...\"] }"
    )

    user_text = (
        f"LEGAL EXPLANATION:\n{explanation}\n\n"
        f"POSSIBLE LEGAL CONCEPTS:\n{concept_list}"
    )

    try:
        resp = client.responses.create(
            model=AUX_MODEL,
            instructions=instructions,
            input=[{"role": "user", "content": user_text}]
        )

        parsed = extract_json_from_text(resp.output_text)
        implied = parsed.get("implied_concepts", [])

        if not isinstance(implied, list):
            return []

        return [c for c in implied if c in concepts]

    except Exception as e:
        print("Concept detection failed:", e)
        print("Explanation preview:", explanation[:300], "...")
        return []


# =========================================================
# MAIN PIPELINE
# =========================================================

def process_explanations(explanations_json_path: str,
                         legal_concepts_json_path: str,
                         csv_path: str,
                         output_json_path: str):

    # Load model explanations (counterfactuals)
    with open(explanations_json_path, "r", encoding="utf-8") as fh:
        explanations_data = json.load(fh)

    # Load legal concepts
    with open(legal_concepts_json_path, "r", encoding="utf-8") as fh:
        concepts_data = json.load(fh)

    # Load CSV (gold explanations)
    csv_map = {}
    with open(csv_path, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            title = row.get("Title")
            analysis = row.get("Analysis")
            if title and analysis:
                csv_map[title] = analysis

    output = {}

    for title, expl_block in explanations_data.items():
        print(f"Detecting concepts for: {title}")

        case_concepts = concepts_data.get(title)
        if not isinstance(case_concepts, dict):
            continue

        concepts = [
            k for k in case_concepts.keys()
            if k not in ("ORIGINAL QUESTION", "COUNTERFACTUALS")
        ]

        if not concepts:
            continue

        entry = {}

        # =================================================
        # ORIGINAL → GOLD EXPLANATION FROM CSV
        # =================================================

        gold_expl = csv_map.get(title)
        if isinstance(gold_expl, str):
            entry["original"] = detect_implied_concepts(gold_expl, concepts)
        else:
            entry["original"] = []

        # =================================================
        # COUNTERFACTUALS → MODEL EXPLANATIONS
        # =================================================

        cf_out = {}

        for concept, cf_list in expl_block.get("counterfactuals", {}).items():
            if not isinstance(cf_list, list):
                continue

            cf_out[concept] = []

            for item in cf_list:
                expl = item.get("explanation")
                val = item.get("value")

                if not isinstance(expl, str):
                    continue

                implied = detect_implied_concepts(expl, concepts)

                cf_out[concept].append({
                    "value": val,
                    "implied_concepts": implied
                })

        entry["counterfactuals"] = cf_out
        output[title] = entry

    with open(output_json_path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)

    print("\nWritten implied concept detections →", output_json_path)


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    EXPLANATIONS_JSON = "path/to/explanations.json"
    LEGAL_CONCEPTS_JSON = "path/to/legal_concepts.json"
    OUTPUT_JSON = "path/to/output.json"
    CSV_PATH = "path/to/questions.csv"

    process_explanations(
        EXPLANATIONS_JSON,
        LEGAL_CONCEPTS_JSON,
        CSV_PATH,
        OUTPUT_JSON
    )
