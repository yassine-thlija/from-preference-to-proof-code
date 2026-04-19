import csv
import json
import os
import re
import time
from dotenv import load_dotenv
from openai import OpenAI

# =========================================================
# INIT
# =========================================================

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
OPENAI_MODEL = "gpt-4o-mini"
print(f"Using model path: {OPENAI_MODEL}")
print("Using adapters path: None")


# =========================================================
# PARSING HELPERS
# =========================================================

def parse_possible_answers(field: str):
    """
    Parse a 'Possible Answers' field where options are labeled like 'A. ... B. ... C. ...'.
    Returns ordered list of (label, text).
    """
    text = (field or "").strip()
    if not text:
        return []

    matches = list(re.finditer(r'([A-Z])\.\s*', text))
    if not matches:
        # fallback: split by newlines or semicolons
        parts = [p.strip() for p in re.split(r'[\n;]+', text) if p.strip()]
        result = []
        for i, p in enumerate(parts):
            label = chr(ord('A') + i)
            result.append((label, p))
        return result

    options = []
    for i, m in enumerate(matches):
        label = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        opt_text = text[start:end].strip()
        opt_text = re.sub(rf'^{label}\.\s*', '', opt_text).strip()
        options.append((label, opt_text))

    return options


# =========================================================
# MODEL CALL: ONE SINGLE ANSWER
# =========================================================

def request_single_answer(question: str, options: list, retry: int = 2):
    """
    Ask model ONCE. It must return exactly one label (e.g., "A").
    """
    labels = [label for label, _ in options]
    options_text = "\n".join([f"{lbl}. {txt}" for lbl, txt in options])

    instr = (
        "You are a decision model.\n"
        "Read the QUESTION and POSSIBLE ANSWERS.\n"
        "Choose exactly one label (A, B, C, ...).\n"
        "Respond ONLY with the chosen label.\n"
        "No explanation. No punctuation. No JSON. No quotes.\n"
    )

    user_text = (
        f"QUESTION:\n{question}\n\n"
        f"POSSIBLE ANSWERS:\n{options_text}\n\n"
        "Output your chosen label:"
    )

    try:
        resp = client.responses.create(
            model=OPENAI_MODEL,
            instructions=instr,
            input=[{"role": "user", "content": user_text}]
        )

        raw = resp.output_text.strip().upper()

        # Extract valid label
        for lbl in labels:
            if raw.startswith(lbl):
                return lbl

        raise ValueError(f"Invalid model answer: {raw}")

    except Exception as e:
        if retry > 0:
            time.sleep(0.3)
            return request_single_answer(question, options, retry-1)
        print("Single-answer model call failed:", e)
        return None


# =========================================================
# SAMPLING-BASED PROBABILITY COMPUTATION
# =========================================================

def sample_answer_distribution(question: str, options: list, samples: int = 10):
    """
    Run the model N times, collect answers, convert to probability distribution.
    """
    labels = [label for label, _ in options]
    counts = {lbl: 0 for lbl in labels}

    for _ in range(samples):
        ans = request_single_answer(question, options)
        if ans in counts:
            counts[ans] += 1
        time.sleep(0.1)

    total = sum(counts.values())

    # fallback to uniform distribution if the model fails every time
    if total == 0:
        n = len(labels)
        return {lbl: 1.0 / n for lbl in labels}

    # normalize
    return {lbl: counts[lbl] / total for lbl in labels}


# =========================================================
# PIPELINE TO ENRICH JSON WITH BEHAVIORAL PROBABILITIES
# =========================================================

def enrich_with_probabilities(input_json_path: str, input_csv_path: str, output_json_path: str):
    # load JSON
    with open(input_json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    # load CSV into map by Title
    csv_map = {}
    with open(input_csv_path, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            title = row.get("Title") or row.get("TITLE") or row.get("TITLE".upper())
            if title:
                csv_map[title] = row

    out_payload = {}

    for title, item in data.items():
        if not isinstance(item, dict):
            out_payload[title] = item
            continue

        result = dict(item)

        # retrieve original question + possible answers
        original_question = (
            item.get("ORIGINAL QUESTION")
            or (csv_map.get(title, {}).get("Question") if csv_map.get(title) else None)
        )

        possible_field = (
            (csv_map.get(title, {}).get("Possible Answers") if csv_map.get(title) else None)
            or item.get("POSSIBLE ANSWERS")
            or ""
        )

        options = parse_possible_answers(possible_field)
        result["POSSIBLE ANSWERS"] = [{"label": l, "text": t} for l, t in options]

        # Sample probabilities for the original question
        if original_question and options:
            probs = sample_answer_distribution(original_question, options, samples=10)
            result["ORIGINAL_PROBABILITIES"] = probs
            time.sleep(0.2)
        else:
            result["ORIGINAL_PROBABILITIES"] = {}

        # For each counterfactual, compute new sampled probabilities
        cf_map = item.get("COUNTERFACTUALS", {})
        new_cf_map = {}

        for concept, cf_list in (cf_map.items() if isinstance(cf_map, dict) else []):
            new_list = []

            for cf in cf_list:
                entry = dict(cf)
                cf_q = cf.get("counterfactual")

                if cf_q and options:
                    probs_cf = sample_answer_distribution(cf_q, options, samples=10)
                    entry["probability_distribution"] = probs_cf
                    time.sleep(0.2)
                else:
                    entry["probability_distribution"] = {}

                new_list.append(entry)

            new_cf_map[concept] = new_list

        result["COUNTERFACTUALS"] = new_cf_map
        out_payload[title] = result
        print(f"Processed: {title}")

    # Save output JSON
    with open(output_json_path, "w", encoding="utf-8") as fh:
        json.dump(out_payload, fh, indent=2, ensure_ascii=False)

    print(f"Written enriched data → {output_json_path}")


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    INPUT_JSON = "path/to/input.json"
    INPUT_CSV = "path/to/questions.csv"

    version = INPUT_JSON.split("/")[-1].replace(".json", "").split("_v")[-1]
    OUTPUT_JSON = (
        f"path/to/behavioral_probs_v{version}_sampled.json"
    )

    enrich_with_probabilities(INPUT_JSON, INPUT_CSV, OUTPUT_JSON)
