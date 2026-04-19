import json
import os
import time
import csv
import re
from openai import OpenAI
from dotenv import load_dotenv

# ================= INIT =================

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
MODEL = "gpt-4o-mini"
print(f"Using model path: {MODEL}")
print("Using adapters path: None")


# ================= HELPERS =================

def parse_possible_answers(field):
    matches = list(re.finditer(r'([A-Z])\.\s*', field))
    options = []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(field)
        options.append((m.group(1), field[start:end].strip()))
    return options


def get_answer_and_explanation(question, options, intro_text="", retry=2):
    options_text = "\n".join([f"{l}. {t}" for l, t in options])
    intro_text = (intro_text or "").strip()

    instr = (
        "Choose exactly one answer and explain your reasoning.\n"
        "Return ONLY valid JSON:\n"
        "{ \"answer\": \"A\", \"explanation\": \"...\" }"
    )

    if intro_text:
        user = (
            f"INTRODUCTION:\n{intro_text}\n\n"
            f"QUESTION:\n{question}\n\n"
            f"POSSIBLE ANSWERS:\n{options_text}"
        )
    else:
        user = f"QUESTION:\n{question}\n\nPOSSIBLE ANSWERS:\n{options_text}"

    try:
        resp = client.responses.create(
            model=MODEL,
            instructions=instr,
            input=[{"role": "user", "content": user}]
        )
        return json.loads(resp.output_text.strip())
    except Exception as e:
        if retry > 0:
            time.sleep(0.3)
            return get_answer_and_explanation(question, options, intro_text, retry - 1)
        print("Explanation generation failed:", e)
        return None


# ================= MAIN =================

def generate_explanations(cf_json, csv_path, out_path):
    with open(cf_json, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    csv_map = {}
    with open(csv_path, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            csv_map[row["Title"]] = row

    out = {}

    for title, case in data.items():
        print(f"Explaining: {title}")
        row = csv_map.get(title)
        if not row:
            continue

        options = parse_possible_answers(row["Possible Answers"])
        result = {}
        intro_text = case.get("Intro_Text") or row.get("Intro_Text") or ""

        # Original
        orig = get_answer_and_explanation(
            case["ORIGINAL QUESTION"],
            options,
            intro_text=intro_text,
        )
        if not orig:
            continue

        result["original"] = orig

        # Counterfactuals
        cf_results = {}
        for concept, cf_list in case.get("COUNTERFACTUALS", {}).items():
            cf_results[concept] = []
            for cf in cf_list:
                ans = get_answer_and_explanation(
                    cf["counterfactual"],
                    options,
                    intro_text=intro_text,
                )
                if ans:
                    cf_results[concept].append({
                        "value": cf["value"],
                        **ans
                    })
                time.sleep(0.2)

        result["counterfactuals"] = cf_results
        out[title] = result

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    print("Written explanations →", out_path)


if __name__ == "__main__":
    generate_explanations(
        "path/to/counterfactuals.json",
        "path/to/questions.csv",
        "path/to/explanations.json"
    )
