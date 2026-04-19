import csv
import json
import os
import re
import time
from json import JSONDecodeError, JSONDecoder
from dotenv import load_dotenv
from openai import OpenAI

# ...existing code...
load_dotenv()

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
OPENAI_MODEL = "gpt-4o-mini"
print(f"Using model path: {OPENAI_MODEL}")
print("Using adapters path: None")

def _extract_json_from_text(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except JSONDecodeError:
        pass
    try:
        decoder = JSONDecoder()
        obj, idx = decoder.raw_decode(text)
        return obj
    except JSONDecodeError:
        pass
    start = text.find('{')
    if start == -1:
        raise JSONDecodeError("No JSON object found", text, 0)
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                candidate = text[start:i+1]
                try:
                    return json.loads(candidate)
                except JSONDecodeError:
                    break
    m = re.search(r'(\{.*\})', text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except JSONDecodeError:
            pass
    raise JSONDecodeError("Could not extract JSON from model output", text, 0)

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
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        opt_text = text[start:end].strip()
        # If the label is included in the opt_text (rare), remove it
        opt_text = re.sub(rf'^{label}\.\s*', '', opt_text).strip()
        options.append((label, opt_text))
    return options

def request_probability_distribution(question: str, options: list, retry: int = 1):
    """
    Ask the model to return a JSON probability distribution over option labels.
    options: list of (label, text)
    Returns dict label->float or None on failure.
    """
    labels = [label for label, _ in options]
    options_text = "\n".join([f"{label}. {text}" for label, text in options])
    
    # NEW improved system prompt
    instr = (
        "You are a decision-making model. Given a single multiple-choice QUESTION and a list of POSSIBLE ANSWERS "
        "(each labeled A., B., ...), return a JSON object representing the model's estimated probabilities for each answer.\n\n"
        "Requirements:\n"
        "1. Respond ONLY with JSON, no explanations or text outside the JSON.\n"
        "2. JSON must have a single key 'probs', which maps each label to a probability between 0 and 1.\n"
        "3. Probabilities must sum exactly to 1.\n"
        "4. Probabilities should reflect your internal confidence in each option. Use decimals (e.g., 0.0 to 1.0).\n"
        "5. Reason internally to produce the most accurate probability distribution, but do NOT include reasoning in the output.\n"
        "6. Example of valid output: {\"probs\": {\"A\": 0.7, \"B\": 0.2, \"C\": 0.1}}"
    )
    
    user_text = f"QUESTION: {question}\n\nPOSSIBLE ANSWERS:\n{options_text}\n\nReturn probabilities over labels: {', '.join(labels)}"
    
    try:
        resp = client.responses.create(
            model=OPENAI_MODEL,
            instructions=instr,
            input=[{"role": "user", "content": user_text}]
        )
        raw = resp.output_text.strip()
        parsed = _extract_json_from_text(raw)
        if not isinstance(parsed, dict) or "probs" not in parsed or not isinstance(parsed["probs"], dict):
            raise ValueError("Unexpected JSON structure")
        probs = parsed["probs"]
        # coerce keys and numeric values
        out = {}
        total = 0.0
        for k, v in probs.items():
            key = str(k).strip()
            try:
                val = float(v)
            except Exception:
                # try parsing strings like "90%"
                s = str(v).strip().rstrip('%')
                val = float(s) / 100.0 if s.replace('.', '', 1).isdigit() else 0.0
            out[key] = val
            total += val
        # If sum deviates, normalize
        if total <= 0:
            # fallback uniform
            n = len(labels)
            return {lbl: 1.0/n for lbl in labels}
        for k in out:
            out[k] = out[k] / total
        return out
    except Exception as e:
        if retry > 0:
            time.sleep(1)
            return request_probability_distribution(question, options, retry=retry-1)
        print(f"Request failed: {e}")
        return None


def enrich_with_probabilities(input_json_path: str, input_csv_path: str, output_json_path: str):
    # load json
    with open(input_json_path, 'r', encoding='utf-8') as fh:
        data = json.load(fh)

    # load csv into map by Title
    csv_map = {}
    with open(input_csv_path, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            title = row.get("Title") or row.get("TITLE") or row.get("Title".upper())
            if not title:
                continue
            csv_map[title] = row

    out_payload = {}
    for title, item in data.items():
        if not isinstance(item, dict):
            out_payload[title] = item
            continue
        result = dict(item)  # shallow copy
        original_question = item.get("ORIGINAL QUESTION") or (csv_map.get(title, {}).get("Question") if csv_map.get(title) else None)
        possible_field = (csv_map.get(title, {}).get("Possible Answers") if csv_map.get(title) else None) or item.get("POSSIBLE ANSWERS") or ""
        options = parse_possible_answers(possible_field)
        # attach parsed possible answers (as list of {"label","text"})
        result["POSSIBLE ANSWERS"] = [{"label": l, "text": t} for l, t in options]

        # request probabilities for original question if we have options and question
        if original_question and options:
            probs = request_probability_distribution(original_question, options)
            result["ORIGINAL_PROBABILITIES"] = probs if probs is not None else {}
            # be polite
            time.sleep(0.2)
        else:
            result["ORIGINAL_PROBABILITIES"] = {}

        # For each counterfactual, request probabilities separately
        cf_map = item.get("COUNTERFACTUALS", {})
        new_cf_map = {}
        for concept, cf_list in (cf_map.items() if isinstance(cf_map, dict) else []):
            if not isinstance(cf_list, list):
                continue
            new_cf_entries = []
            for cf in cf_list:
                entry = dict(cf)
                cf_q = cf.get("counterfactual")
                if cf_q and options:
                    probs_cf = request_probability_distribution(cf_q, options)
                    entry["probability_distribution"] = probs_cf if probs_cf is not None else {}
                    time.sleep(0.2)
                else:
                    entry["probability_distribution"] = {}
                new_cf_entries.append(entry)
            new_cf_map[concept] = new_cf_entries

        result["COUNTERFACTUALS"] = new_cf_map
        out_payload[title] = result
        print(f"Enriched '{title}'")

    with open(output_json_path, 'w', encoding='utf-8') as outfh:
        json.dump(out_payload, outfh, ensure_ascii=False, indent=2)

    print(f"Wrote enriched data to {output_json_path}")

if __name__ == "__main__":
    # Configure these paths manually before running
    INPUT_JSON = "path/to/input.json"
    INPUT_CSV = "path/to/questions.csv"
    version = INPUT_JSON.split("/")[-1].replace(".json", "").split("_v")[-1]
    OUTPUT_JSON = f"path/to/output.json"

    enrich_with_probabilities(INPUT_JSON, INPUT_CSV, OUTPUT_JSON)
