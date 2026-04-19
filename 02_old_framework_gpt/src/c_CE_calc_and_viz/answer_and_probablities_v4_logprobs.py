import csv
import json
import math
import os
import re
import time
from dotenv import load_dotenv
from openai import OpenAI
import re

# =========================================================
# INIT
# =========================================================

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
OPENAI_MODEL = "gpt-4o-mini"
print(f"Using model path: {OPENAI_MODEL}")
print("Using adapters path: None")


# =========================================================
# ANSWER PARSER (STRONG VERSION)
# =========================================================



def parse_possible_answers(field):
    # Remove surrounding brackets if present
    field = field.strip().lstrip("[").rstrip("]")

    # Split ONLY at "'A." "'B." "'C." ... style markers
    parts = re.split(r"\s*'(?=[A-Z]\.)", field)

    options = []

    for part in parts:
        part = part.strip().rstrip(",").rstrip("'").strip()
        if not part:
            continue

        # Extract first capital letter + text
        m = re.match(r"([A-Z])\.\s*(.*)", part)
        if m:
            letter = m.group(1)
            text = m.group(2).strip()
            options.append((letter, text))

    return options




# =========================================================
# LOGPROB-BASED PROBABILITY COMPUTATION
# =========================================================

def request_logprob_distribution(question: str, options: list):

    """
    Produce probability distribution over answer labels using model logprobs
    AND print the top-5 logprobs seen for debugging/inspection.
    """

    labels = [lbl for lbl, _ in options]

    options_prompt = "\n".join([f"{lbl}. {txt}" for lbl, txt in options])

    user_prompt = (
        "Select only the label (A,B,C,...):\n\n"
        f"QUESTION:\n{question}\n\n"
        f"ANSWERS:\n{options_prompt}\n"
    )

    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": user_prompt}],
        logprobs=True,
        top_logprobs=5,
        temperature=0
    )

    top = resp.choices[0].logprobs.content[0].top_logprobs

    # =========================================================
    # PRINT TOP 5 RAW LOGPROBS FOR DEBUGGING
    # =========================================================
    print("\nTop-5 logprobs for this answer call:")
    print("Token".ljust(20), "Logprob".ljust(20), "Prob")
    print("-" * 60)

    for entry in top:
        token = entry.token
        logp = entry.logprob
        prob = math.exp(logp)
        print(
            token.ljust(20),
            f"{logp:.6f}".ljust(20),
            f"{prob:.6f}"
        )

    print("-" * 60)

    # =========================================================
    # CONVERT ONLY OPTION LABEL LOGPROBS TO PROBABILITY
    # =========================================================

    token_logprobs = {entry.token: entry.logprob for entry in top}

    raw = {}

    for lbl in labels:
        logp = token_logprobs.get(lbl)
        if logp is None:
            raw[lbl] = 0.0
        else:
            raw[lbl] = math.exp(logp)

    total = sum(raw.values())

    if total == 0:
        return {lbl: 1 / len(labels) for lbl in labels}

    return {lbl: raw[lbl] / total for lbl in labels}



# =========================================================
# PIPELINE
# =========================================================

def enrich_with_logprobs(input_json_path: str, input_csv_path: str, output_json_path: str):

    # --------------------
    # load JSON
    # --------------------
    with open(input_json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    # --------------------
    # load CSV lookup
    # --------------------
    csv_map = {}
    with open(input_csv_path, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            title = row.get("Title") or row.get("TITLE")
            if title:
                csv_map[title] = row

    # --------------------
    # process
    # --------------------
    out_payload = {}

    for title, item in data.items():

        print(f"\nProcessing → {title}")

        if not isinstance(item, dict):
            out_payload[title] = item
            continue

        row = csv_map.get(title, {})

        result = dict(item)

        original_question = (
            item.get("ORIGINAL QUESTION")
            or row.get("Question")
        )

        options_text = row.get("Possible Answers", "")
        options = parse_possible_answers(options_text)

        # attach possible answers
        result["POSSIBLE ANSWERS"] = [
            {"label": l, "text": t} for l, t in options
        ]

        # ORIGINAL PROBABILITIES
        if original_question and options:
            p = request_logprob_distribution(original_question, options)
            result["ORIGINAL_PROBABILITIES"] = p
            time.sleep(0.2)
        else:
            result["ORIGINAL_PROBABILITIES"] = {}

        # COUNTERFACTUALS
        cf_map = item.get("COUNTERFACTUALS", {})
        new_cf_map = {}

        for concept, cf_list in cf_map.items():
            new_list = []
            for cf in cf_list:
                entry = dict(cf)
                cf_q = cf.get("counterfactual")

                if cf_q and options:
                    p_cf = request_logprob_distribution(cf_q, options)
                    entry["probability_distribution"] = p_cf
                    time.sleep(0.2)
                else:
                    entry["probability_distribution"] = {}

                new_list.append(entry)

            new_cf_map[concept] = new_list

        result["COUNTERFACTUALS"] = new_cf_map

        out_payload[title] = result

    # --------------------
    # WRITE OUT
    # --------------------
    with open(output_json_path, "w", encoding="utf-8") as outfh:
        json.dump(out_payload, outfh, indent=2, ensure_ascii=False)

    print("\n✓ Done!")
    print("Wrote enriched dataset →", output_json_path)


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":

    INPUT_JSON = "path/to/input.json"
    INPUT_CSV  = "path/to/questions.csv"
    OUTPUT_JSON = "path/to/output.json"

    enrich_with_logprobs(INPUT_JSON, INPUT_CSV, OUTPUT_JSON)
