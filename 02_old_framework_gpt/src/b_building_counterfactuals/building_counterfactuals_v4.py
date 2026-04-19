import csv
import json
import os
import re
from json import JSONDecodeError, JSONDecoder
from openai import OpenAI
from dotenv import load_dotenv

# Initialize the OpenAI client
load_dotenv()

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY")
)
OPENAI_MODEL = "gpt-4o-mini"
print(f"Using model path: {OPENAI_MODEL}")
print("Using adapters path: None")

def _extract_json_from_text(text: str):
    text = text.strip()
    # 1) Try direct load
    try:
        return json.loads(text)
    except JSONDecodeError:
        pass
    # 2) Try raw_decode to parse a JSON prefix
    try:
        decoder = JSONDecoder()
        obj, idx = decoder.raw_decode(text)
        return obj
    except JSONDecodeError:
        pass
    # 3) Fallback: find the first balanced {...} substring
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
    # 4) Last resort: regex (may fail on nested braces)
    m = re.search(r'(\{.*\})', text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except JSONDecodeError:
            pass
    raise JSONDecodeError("Could not extract JSON from model output", text, 0)

def generate_counterfactuals(question: str, concept: str, original_value: str,
                             min_count: int = 1, max_count: int = 4, retries: int = 2):

    # Escape braces so Python f-strings do not break if the question contains { or }
    safe_question = question.replace("{", "{{").replace("}", "}}")
    safe_original_value = original_value.replace("{", "{{").replace("}", "}}")

    instructions = f"""
You are a legal reasoning expert. Your task is to generate counterfactual VALUES for a given legal CONCEPT that meaningfully alter the legal analysis or potential legal outcome of the ORIGINAL QUESTION.
Your output must follow these rules exactly:
1. The COUNTERFACTUAL must preserve the entire text of the ORIGINAL QUESTION **verbatim**, except for the minimal change needed to substitute the new VALUE.
2. A valid counterfactual MUST start from and fully include the EXACT text inside this block:
<<<ORIGINAL_QUESTION>>>
{safe_question}
<<<END_ORIGINAL_QUESTION>>>
You MUST return the **full question**, from the first character to the last, unchanged except for the minimal substitution of the ORIGINAL VALUE with the new VALUE.
The rewritten counterfactual MUST begin with the same first sentence as the ORIGINAL QUESTION.  
Outputting only a sentence or partial excerpt is strictly forbidden.
3. The following are NOT allowed:
- outputting only the modified sentence,
- summarizing, rewriting, paraphrasing, or shortening any part of the ORIGINAL QUESTION,
- removing or reordering sentences,
- adding unrelated facts.
All text not directly impacted by the VALUE change must remain identical to the ORIGINAL QUESTION.
4. You MUST explicitly replace the ORIGINAL VALUE shown below, or—if it does not appear verbatim—modify ONLY the smallest possible substring of the clause that expresses the CONCEPT:
<<<ORIGINAL_VALUE>>>
{safe_original_value}
<<<END_ORIGINAL_VALUE>>>
No other part of the question may be changed.
5. ONLY generate a new VALUE if changing it could plausibly alter the legal outcome. Avoid neutral, synonymous, stylistic, or low-impact variations.
6. Your response MUST be ONLY a JSON object of this exact structure:
{{
  "new_values": [
    {{"value": "...", "counterfactual": "..."}},
    {{"value": "...", "counterfactual": "..."}}
  ]
}}
The array length must be between {min_count} and {max_count}, and each "counterfactual" MUST contain the **full rewritten original question** with only the minimal edit required.
"""

    user_text = (
        f"CONCEPT: {concept}\n"
        f"ORIGINAL VALUE: {original_value}\n\n"
        "Return only valid JSON."
    )

    attempt = 0
    while attempt <= retries:
        attempt += 1
        try:
            resp = client.responses.create(
                model=OPENAI_MODEL,
                instructions=instructions,
                input=[{"role": "user", "content": user_text}]
            )
            raw = resp.output_text.strip()

            try:
                parsed = _extract_json_from_text(raw)
            except JSONDecodeError as ex:
                preview = (raw[:1000] + '...') if len(raw) > 1000 else raw
                print(f"JSON parse error for concept '{concept}': {ex}. Model output preview:\n{preview}")

                if attempt <= retries:
                    continue
                return []

            if not isinstance(parsed, dict) or "new_values" not in parsed or not isinstance(parsed["new_values"], list):
                print(f"Model returned JSON with unexpected structure for concept '{concept}': {parsed}")

                if attempt <= retries:
                    continue
                return []

            new_values = parsed["new_values"]

            # Normalize entries: ensure dicts with value & counterfactual
            clean = []
            for nv in new_values:
                if not isinstance(nv, dict):
                    continue

                val = nv.get("value") or nv.get("VALUE") or None
                cf = nv.get("counterfactual") or nv.get("COUNTERFACTUAL") or None

                if isinstance(val, str) and isinstance(cf, str):
                    clean.append({"value": val, "counterfactual": cf})

            if len(clean) > max_count:
                clean = clean[:max_count]

            if len(clean) < min_count:
                print(f"Generated {len(clean)} alternatives for '{concept}' (need >= {min_count}). Retrying (attempt {attempt}/{retries})...")
                if attempt <= retries:
                    user_text = user_text + f"\n\nPlease ensure you return at least {min_count} entries in new_values."
                    continue

            return clean

        except Exception as e:
            print(f"Error generating counterfactuals for concept '{concept}': {e}")
            if attempt <= retries:
                continue
            return []

    return []


def process_one_example(input_json_path: str, output_json_path: str):
    # Load the input JSON and take only the first example
    with open(input_json_path, mode='r', encoding='utf-8') as fh:
        data = json.load(fh)

    if not isinstance(data, dict) or len(data) == 0:
        print("Input JSON is empty or not a mapping.")
        return

    first_title = next(iter(data.keys()))
    item = data[first_title]
    if not isinstance(item, dict):
        print("First item is not a dict, aborting.")
        return

    question = item.get("ORIGINAL QUESTION")
    if not question:
        print(f"No ORIGINAL QUESTION found for '{first_title}', aborting.")
        return

    result = {}
    # keep original concepts as-is
    for k, v in item.items():
        result[k] = v

    # build counterfactuals map: concept -> list of {value, counterfactual}
    cf_map = {}
    for concept, original_value in item.items():
        if concept == "ORIGINAL QUESTION":
            continue
        # skip None or complex structures
        if original_value is None:
            continue
        # convert non-str primitive to string for prompting
        orig_val_str = original_value if isinstance(original_value, str) else json.dumps(original_value, ensure_ascii=False)
        new_values = generate_counterfactuals(question, concept, orig_val_str)
        if new_values:
            cf_map[concept] = new_values

    # Attach counterfactuals under a single key
    result["COUNTERFACTUALS"] = cf_map

    # Output only the single processed title mapped to its result
    out_payload = {first_title: result}
    with open(output_json_path, mode='w', encoding='utf-8') as out_fh:
        json.dump(out_payload, out_fh, indent=2, ensure_ascii=False)

    print(f"Wrote counterfactuals for '{first_title}' to {output_json_path}")

def process_first_n_examples(input_json_path: str, output_json_path: str, n: int = 10):
    with open(input_json_path, mode='r', encoding='utf-8') as fh:
        data = json.load(fh)

    if not isinstance(data, dict) or len(data) == 0:
        print("Input JSON is empty or not a mapping.")
        return

    titles = list(data.keys())[:n]
    out_payload = {}

    for title in titles:
        item = data.get(title)
        if not isinstance(item, dict):
            print(f"Skipping '{title}': item is not a dict.")
            continue

        question = item.get("ORIGINAL QUESTION")
        if not question:
            print(f"Skipping '{title}': no ORIGINAL QUESTION found.")
            continue

        # copy original concepts
        result = {k: v for k, v in item.items()}

        # build counterfactuals map for this item
        cf_map = {}
        for concept, original_value in item.items():
            if concept == "ORIGINAL QUESTION":
                continue
            if original_value is None:
                continue
            orig_val_str = original_value if isinstance(original_value, str) else json.dumps(original_value, ensure_ascii=False)
            new_values = generate_counterfactuals(question, concept, orig_val_str)
            if new_values:
                cf_map[concept] = new_values

        result["COUNTERFACTUALS"] = cf_map
        out_payload[title] = result
        print(f"Processed '{title}'")

    with open(output_json_path, mode='w', encoding='utf-8') as out_fh:
        json.dump(out_payload, out_fh, indent=2, ensure_ascii=False)

    print(f"Wrote counterfactuals for {len(out_payload)} examples to {output_json_path}")

if __name__ == "__main__":
    # Configure these paths manually before running
    INPUT_JSON = "path/to/input.json"
    OUTPUT_JSON = "path/to/output.json"

    # Process first 10 examples
    process_first_n_examples(INPUT_JSON, OUTPUT_JSON, n=15)
