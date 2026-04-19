import csv
import json
import os
import re
import argparse
from datetime import datetime
from json import JSONDecodeError, JSONDecoder
from pathlib import Path
import torch
from transformers import (
    AutoTokenizer,
    Mistral3ForConditionalGeneration,
)
from peft import PeftModel


# ===============================
# Load Magistral Model
# ===============================

MODEL_ID = os.environ.get("MAGISTRAL_MODEL", "path/to/model")
BASE_MODEL_ID = os.environ.get("MAGISTRAL_BASE_MODEL")
TOKENIZER_ID = os.environ.get("MAGISTRAL_TOKENIZER")

model_ref = os.path.expanduser(MODEL_ID)
adapter_config_path = Path(model_ref) / "adapter_config.json"
is_lora_adapter = bool(BASE_MODEL_ID) or adapter_config_path.is_file()

if is_lora_adapter:
    adapter_cfg = {}
    if adapter_config_path.is_file():
        with adapter_config_path.open("r", encoding="utf-8") as f:
            adapter_cfg = json.load(f)

    base_model_id = BASE_MODEL_ID or adapter_cfg.get("base_model_name_or_path") or "mistralai/Magistral-Small-2509"

    tokenizer_source = TOKENIZER_ID or base_model_id
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        tokenizer_type="mistral",
    )

    base_model = Mistral3ForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, model_ref).eval()
else:
    tokenizer_source = TOKENIZER_ID or model_ref
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        tokenizer_type="mistral",
    )

    model = Mistral3ForConditionalGeneration.from_pretrained(
        model_ref,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()

if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

if is_lora_adapter:
    print(f"Using model path: {base_model_id}")
    print(f"Using adapters path: {model_ref}")
else:
    print(f"Using model path: {model_ref}")
    print("Using adapters path: None")




# ===============================
# JSON Extraction Utilities
# ===============================

def normalize_title_key(value: str) -> str:
    return " ".join(value.strip().split()).lower()


def load_context_by_title_from_csv(csv_path: str) -> dict:
    context_map = {}
    csv_file = Path(csv_path)

    with csv_file.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, skipinitialspace=True)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {csv_file}")

        field_lookup = {name.strip().lower(): name for name in reader.fieldnames}
        title_col = field_lookup.get("question_title")
        intro_col = field_lookup.get("intro_text")
        question_col = field_lookup.get("question_text")

        if title_col is None:
            raise ValueError(f"Missing 'Question_Title' column in CSV: {csv_file}")
        if intro_col is None:
            raise ValueError(f"Missing 'Intro_Text' column in CSV: {csv_file}")
        if question_col is None:
            raise ValueError(f"Missing 'Question_Text' column in CSV: {csv_file}")

        for row in reader:
            title = (row.get(title_col) or "").strip()
            intro = (row.get(intro_col) or "").strip()
            question = (row.get(question_col) or "").strip()
            if not title:
                continue

            context_map[normalize_title_key(title)] = {
                "introduction": intro,
                "question": question,
            }

    return context_map


def strip_markdown_fences(text: str) -> str:
    text = text.strip()

    # Handle ```json ... ``` OR ``` ... ```
    if text.startswith("```"):
        lines = text.splitlines()

        # remove first fence
        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        # remove trailing fence
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]

        text = "\n".join(lines).strip()

    return text


def _extract_json_from_text(text: str):
    # NEW: clean markdown wrappers before parsing
    print("========================================")
    print(text)
    print("========================================")
    
    text = strip_markdown_fences(text).strip()

    # 1) Try direct load
    try:
        return json.loads(text)
    except JSONDecodeError:
        pass

    # 2) Try prefix JSON parse
    try:
        decoder = JSONDecoder()
        obj, idx = decoder.raw_decode(text)
        return obj
    except JSONDecodeError:
        pass

    # 3) Search for first balanced {...}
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

    # 4) Regex fallback
    m = re.search(r'(\{.*\})', text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except JSONDecodeError:
            pass

    raise JSONDecodeError("Could not extract JSON from model output", text, 0)


# ===============================
# Magistral text generation helper
# ===============================

def magistral_generate(messages, max_new_tokens=4000):
    tokenized = tokenizer.apply_chat_template(
        messages,
        return_dict=True,
    )

    input_ids = torch.tensor(
        tokenized["input_ids"], device=model.device
    ).unsqueeze(0)

    attention_mask = torch.tensor(
        tokenized["attention_mask"], device=model.device
    ).unsqueeze(0)

    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            top_p=None,
            top_k=None,
        )

    generated = output[0][input_ids.shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# ===============================
# Counterfactual Generator
# ===============================


def generate_counterfactuals(
    introduction: str,
    question: str,
    concept: str,
    original_value: str,
    min_count: int = 1,
    max_count: int = 4,
    retries: int = 2,
):
    safe_introduction = introduction.replace("{", "{{").replace("}", "}}")
    safe_question = question.replace("{", "{{").replace("}", "}}")
    safe_concept = concept.replace("{", "{{").replace("}", "}}")
    safe_original_value = original_value.replace("{", "{{").replace("}", "}}")

    system_prompt = f"""
You are a legal counterfactual editor.

Your task is to generate ALTERNATIVE VALUES for one factual CONCEPT from the ORIGINAL QUESTION, and for each alternative value produce a coherent COUNTERFACTUAL version of the ORIGINAL QUESTION.

You will receive:
1) INTRODUCTION: legal-doctrinal context.
2) ORIGINAL QUESTION: the factual scenario to rewrite.
3) CONCEPT: the factual concept being altered.
4) ORIGINAL VALUE: the current value of that concept.

Use INTRODUCTION only to understand legal context.
Do NOT rewrite INTRODUCTION.
Do NOT add doctrine, legal analysis, holdings, or explanations.

REFERENCE INTRODUCTION (do not print these markers):
<<<INTRODUCTION>>>
{safe_introduction}
<<<END_INTRODUCTION>>>

REFERENCE QUESTION (do not print these markers):
<<<ORIGINAL_QUESTION>>>
{safe_question}
<<<END_ORIGINAL_QUESTION>>>

Global objective:
Produce alternative values that are legally meaningful and counterfactuals that remain coherent, natural, and as close as possible to the ORIGINAL QUESTION.

Hard rules:
1) The counterfactual must remain a single coherent factual scenario.
2) Preserve the ORIGINAL QUESTION as much as possible, but coherence takes priority over strict minimality.
3) Change the target fact and only those additional words that must change as a direct consequence of that new value.
4) Do NOT change unrelated facts.
5) Do NOT add new people, conversations, motives, evidence, backstory, job offers, discoveries, or legal reasoning.
6) Do NOT globally rewrite, summarize, compress, or reorganize the question.
7) Keep the same overall wording, sentence order, and narrative structure whenever possible.
8) If changing the target fact makes nearby text inconsistent, you may make the smallest necessary conforming edits to restore coherence.
9) Conforming edits are allowed only when directly required by the changed value.
10) Do NOT make cascading edits beyond what is needed for coherence.
11) Do NOT make the scenario “more interesting.”
12) If the ORIGINAL QUESTION ends mid-sentence or as a fragment, preserve that same incomplete ending style unless a small local edit is strictly required for coherence.
13) Prefer alternative values that are realistically capable of changing the legal analysis or likely outcome.
14) Prefer alternatives that can be implemented cleanly in the existing text.
15) If a proposed value would require too much rewriting, do not use it.
16) If no coherent counterfactual can be produced with limited local edits, return:
{{"new_values": []}}

Editing discipline:
- First identify the factual proposition in the ORIGINAL QUESTION that corresponds to the CONCEPT and ORIGINAL VALUE.
- Then replace that proposition with a new plausible value.
- Then make only the minimal nearby conforming edits needed so that the full question still reads naturally and consistently.
- The new value must be reflected in the actual counterfactual text, not just listed in the JSON.

Allowed conforming edits:
- If residence changes, later references to that residence may change.
- If duration changes, nearby wording that presupposes the old duration may change.
- If future plans change, nearby phrases that directly express those plans may change.
- If a place changes, directly dependent destination/reference phrases may change.

Forbidden edits:
- Adding a new sentence to justify the change.
- Adding a new event or encounter.
- Adding a new explanation of why the person changed plans.
- Rewriting multiple unrelated facts to amplify legal effect.
- Changing a different concept instead of the requested concept.

Output requirements:
- Each "value" must be only the alternative value, not an explanation.
- Each "counterfactual" must be the full rewritten question text only.
- Return only valid JSON.

Your response MUST be ONLY a valid JSON object in exactly this form:

{{
  "new_values": [
    {{"value": "...", "counterfactual": "..."}},
    {{"value": "...", "counterfactual": "..."}}
  ]
}}

The array length must be between {min_count} and {max_count}.
Return no prose outside the JSON.
"""

    user_text = f"""
Work on this single edit target only.

CONCEPT TO CHANGE:
{safe_concept}

CURRENT VALUE OF THAT CONCEPT:
{safe_original_value}

TASK:
Produce between {min_count} and {max_count} alternative values for this concept.

For each alternative:
1) Change the factual proposition expressed by this concept/value in the ORIGINAL QUESTION.
2) Rewrite the ORIGINAL QUESTION into a coherent counterfactual.
3) Preserve all unrelated facts.
4) Do not add new facts, people, motives, events, evidence, or explanation.
5) Make only the smallest set of edits needed for coherence.
6) Include only alternatives that can be implemented cleanly with limited local edits.

What to optimize for:
- legal meaningfulness
- local coherence
- closeness to the original wording
- minimal but sufficient conforming edits

Important:
- The "value" must be only the new value, not a sentence.
- The "counterfactual" must be the full rewritten question text.
- The rewritten text must stay as close as possible to the original question.
- If the original question ends as a fragment, preserve that fragment style unless a tiny local edit is required.
- Do not output any explanation.

Return only valid JSON.
"""

    attempt = 0
    while attempt <= retries:
        attempt += 1

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]

        raw = magistral_generate(messages)

        try:
            parsed = _extract_json_from_text(raw)
        except JSONDecodeError as ex:
            preview = (raw[:1000] + "...") if len(raw) > 1000 else raw
            print(f"JSON parse error for concept '{concept}': {ex}. Output preview:\n{preview}")

            if attempt <= retries:
                user_text += (
                    "\n\nRetry guidance:"
                    "\n- Return valid JSON only."
                    "\n- Do not add prose outside the JSON."
                    "\n- Keep each value short."
                    "\n- Keep each counterfactual close to the original question."
                )
                continue
            return []

        if (
            not isinstance(parsed, dict)
            or "new_values" not in parsed
            or not isinstance(parsed["new_values"], list)
        ):
            print(f"Unexpected JSON structure for '{concept}': {parsed}")

            if attempt <= retries:
                user_text += (
                    "\n\nRetry guidance:"
                    "\n- Return exactly one JSON object with key 'new_values'."
                    "\n- 'new_values' must be a list of objects with keys 'value' and 'counterfactual'."
                )
                continue
            return []

        clean = []
        for nv in parsed["new_values"]:
            if not isinstance(nv, dict):
                continue

            val = nv.get("value") or nv.get("VALUE")
            cf = nv.get("counterfactual") or nv.get("COUNTERFACTUAL")

            if isinstance(val, str) and isinstance(cf, str):
                val = val.strip()
                cf = cf.strip()
                if val and cf:
                    clean.append({"value": val, "counterfactual": cf})

        if len(clean) > max_count:
            clean = clean[:max_count]

        if len(clean) < min_count:
            print(
                f"Generated {len(clean)} alternatives for '{concept}' "
                f"(need >= {min_count}). Retrying ({attempt}/{retries})..."
            )

            if attempt <= retries:
                user_text += (
                    "\n\nRetry guidance:"
                    "\n- Your previous answer did not produce enough valid alternatives."
                    "\n- Do not invent new facts."
                    "\n- Stay closer to the original wording."
                    "\n- Produce alternatives only if they can be implemented coherently with local edits."
                    f"\n- Return at least {min_count} valid entries."
                )
                continue

        return clean

    return []


# ===============================
# Single Example Processor
# ===============================

def process_one_example(input_json_path: str, output_json_path: str, context_map: dict):
    with open(input_json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, dict) or len(data) == 0:
        print("Input JSON is empty or not a mapping.")
        return

    first_title = next(iter(data.keys()))
    item = data[first_title]

    if not isinstance(item, dict):
        print("First item is not a dict, aborting.")
        return

    csv_context = context_map.get(normalize_title_key(first_title), {})
    introduction = csv_context.get("introduction", "")
    if not introduction:
        print(f"No CSV introduction match for '{first_title}', aborting.")
        return

    question = csv_context.get("question", "")
    if not question:
        print(f"No CSV Question_Text match for '{first_title}', aborting.")
        return

    result = {k: v for k, v in item.items()}
    cf_map = {}

    for concept, original_value in item.items():
        if concept == "ORIGINAL QUESTION":
            continue
        if original_value is None:
            continue

        orig_val_str = (
            original_value
            if isinstance(original_value, str)
            else json.dumps(original_value, ensure_ascii=False)
        )

        new_values = generate_counterfactuals(
            introduction=introduction,
            question=question,
            concept=concept,
            original_value=orig_val_str,
        )

        if new_values:
            cf_map[concept] = new_values

    result["COUNTERFACTUALS"] = cf_map
    out_payload = {first_title: result}

    with open(output_json_path, "w", encoding="utf-8") as out_fh:
        json.dump(out_payload, out_fh, indent=2, ensure_ascii=False)

    print(f"Wrote counterfactuals for '{first_title}' to {output_json_path}")


# ===============================
# Multi-example batch runner
# ===============================

def process_first_n_examples(
    input_json_path: str,
    output_json_path: str,
    context_map: dict,
    n: int = 10,
):
    with open(input_json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, dict) or len(data) == 0:
        print("Input JSON is empty or not a mapping.")
        return

    titles = list(data.keys()) if n is None or n < 0 else list(data.keys())[:n]
    out_payload = {}

    for title in titles:
        item = data.get(title)

        if not isinstance(item, dict):
            print(f"Skipping '{title}': item not a dict.")
            continue

        csv_context = context_map.get(normalize_title_key(title), {})
        introduction = csv_context.get("introduction", "")
        if not introduction:
            print(f"Skipping '{title}': no matching Intro_Text in CSV.")
            continue

        question = csv_context.get("question", "")
        if not question:
            print(f"Skipping '{title}': no matching Question_Text in CSV.")
            continue

        result = {k: v for k, v in item.items()}
        cf_map = {}

        for concept, original_value in item.items():
            if concept in {"ORIGINAL QUESTION", "INTRODUCTION", "Introduction", "ORIGINAL INTRODUCTION", "INTRO"}:
                continue
            if original_value is None:
                continue

            orig_val_str = (
                original_value
                if isinstance(original_value, str)
                else json.dumps(original_value, ensure_ascii=False)
            )

            new_values = generate_counterfactuals(
                introduction=introduction,
                question=question,
                concept=concept,
                original_value=orig_val_str,
            )

            if new_values:
                cf_map[concept] = new_values

        result["COUNTERFACTUALS"] = cf_map
        out_payload[title] = result

        print(f"Processed '{title}'")

    with open(output_json_path, "w", encoding="utf-8") as out_fh:
        json.dump(out_payload, out_fh, indent=2, ensure_ascii=False)

    print(f"Wrote counterfactuals for {len(out_payload)} examples to {output_json_path}")


# ===============================
# Run
# ===============================

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    default_run_tag = datetime.now().strftime("%d%b")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(
            script_dir
            / "../a_concept_extraction/legal_concepts_json/legal_concepts_magistral_flattened.json"
        ),
        help="Input flattened concepts JSON",
    )
    parser.add_argument(
        "--output",
        default=str(
            script_dir
            / f"alt_values_and_counterfactuals_json_run_{default_run_tag}/legal_concepts_with_counterfactuals_magistral.json"
        ),
        help="Output JSON with generated counterfactuals",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=-1,
        help="Maximum examples to process; -1 processes all",
    )
    parser.add_argument(
        "--glannon-csv",
        default=str(
            script_dir
            / "../../../Phase_train/src/a_train_magistral/glannon_dataset.csv"
        ),
        help="CSV containing Question_Title and Intro_Text",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    context_map = load_context_by_title_from_csv(args.glannon_csv)

    process_first_n_examples(
        input_json_path=args.input,
        output_json_path=str(output_path),
        context_map=context_map,
        n=args.max_examples,
    )
