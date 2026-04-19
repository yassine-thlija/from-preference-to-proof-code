import argparse
import json
import re
import csv
import time
import os
from pathlib import Path
from json import JSONDecodeError, JSONDecoder
from typing import Dict, List, Any, Optional

import torch
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration


# ===============================
# Load Magistral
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
    if not base_model_id:
        raise ValueError(
            "LoRA adapter detected but base model is unknown. "
            "Set MAGISTRAL_BASE_MODEL or pass --base-model in the pipeline script."
        )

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
    from peft import PeftModel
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
# Markdown fence cleaner
# ===============================

def strip_markdown_fences(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


# ===============================
# Robust JSON extraction
# ===============================

def extract_json_from_text(text: str):
    text = strip_markdown_fences(text).strip()

    if not text:
        raise JSONDecodeError("Empty model output", text, 0)

    # direct parse
    try:
        return json.loads(text)
    except JSONDecodeError:
        pass

    # prefix JSON
    try:
        decoder = JSONDecoder()
        obj, _ = decoder.raw_decode(text)
        return obj
    except JSONDecodeError:
        pass

    # balanced braces scan
    start = text.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except Exception:
                        break

    # regex fallback
    m = re.search(r"(\{.*\})", text, flags=re.DOTALL)
    if m:
        return json.loads(m.group(1))

    raise JSONDecodeError("Could not extract JSON", text, 0)


# ===============================
# Magistral generation helper
# ===============================

def magistral_generate(messages, max_new_tokens=512) -> str:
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
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
        )

    generated = out[0][input_ids.shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# ===============================
# Concept formatting utilities
# ===============================

def get_concept_names(case_concepts: Dict[str, Any]) -> List[str]:
    return [
        k for k in case_concepts.keys()
        if k not in ("ORIGINAL QUESTION", "COUNTERFACTUALS", "Intro_Text")
    ]


def build_concepts_with_values_block(case_concepts: Dict[str, Any]) -> str:
    """
    Produces a prompt-friendly concept list with:
    - concept name
    - original value
    - possible counterfactual values (from COUNTERFACTUALS)
    """
    cf_block = case_concepts.get("COUNTERFACTUALS", {})
    lines = []

    for concept, original_value in case_concepts.items():
        if concept in ("ORIGINAL QUESTION", "COUNTERFACTUALS", "Intro_Text"):
            continue

        possible_values = []
        if isinstance(cf_block, dict) and isinstance(cf_block.get(concept), list):
            for entry in cf_block[concept]:
                v = entry.get("value")
                if isinstance(v, str) and v.strip():
                    possible_values.append(v.strip())

        # deduplicate while preserving order
        seen = set()
        possible_values = [v for v in possible_values if not (v in seen or seen.add(v))]

        lines.append(f"- concept: {concept}")
        lines.append(f"  original_value: {str(original_value)}")

    return "\n".join(lines)


# ===============================
# Concept Importance Scoring (Magistral)
# ===============================

def detect_implied_concepts(
    explanation: str,
    concept_names: List[str],
    concepts_with_values_block: str,
    retries: int = 2,
) -> Dict[str, int]:

    system_prompt = """
You are analyzing a legal explanation.

Your task:
For EACH listed legal concept, assign an integer importance score from 0 to 4.

Rubric:
- 0 = not present / irrelevant
- 1 = mentioned only as background
- 2 = relevant supporting factor
- 3 = major reason
- 4 = decisive or contrastive reason

You are given each concept and its value.

Return ONLY valid JSON of the exact form:
{ "importance": { "concept_name": 0 } }

Rules:
- Include all listed concepts exactly once as keys in "importance".
- Scores must be integers in [0, 4].
- Do not include commentary or markdown.
""".strip()

    user_prompt = (
        f"LEGAL EXPLANATION:\n{explanation}\n\n"
        f"CONCEPTS:\n{concepts_with_values_block}"
    )

    while retries >= 0:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        raw = magistral_generate(messages)

        try:
            parsed = extract_json_from_text(raw)
        except Exception:
            retries -= 1
            time.sleep(0.2)
            continue

        importance = parsed.get("importance", {})

        if isinstance(importance, dict):
            cleaned = {}
            for concept in concept_names:
                raw_score = importance.get(concept, 0)
                try:
                    score = int(raw_score)
                except Exception:
                    score = 0
                if score < 0:
                    score = 0
                if score > 4:
                    score = 4
                cleaned[concept] = score
            return cleaned

        # Backward-compatibility fallback if model returns old list format.
        implied = parsed.get("implied_concepts", [])
        if isinstance(implied, list):
            cleaned = {concept: 0 for concept in concept_names}
            for concept in implied:
                if isinstance(concept, str) and concept in cleaned:
                    cleaned[concept] = 1
            return cleaned

        retries -= 1

    print("Concept importance scoring failed for explanation:")
    print(explanation[:300], "...\n")
    return {concept: 0 for concept in concept_names}


# ===============================
# MAIN PIPELINE
# ===============================

def process_gold_explanations(
    explanations_json_path: str,
    legal_concepts_json_path: str,
    csv_path: str,
    output_json_path: str,
):

    # Only process titles that appear in this file
    with open(explanations_json_path, "r", encoding="utf-8") as fh:
        explanations_data = json.load(fh)

    # Concept values per Title (new format contains COUNTERFACTUALS)
    with open(legal_concepts_json_path, "r", encoding="utf-8") as fh:
        concepts_data = json.load(fh)

    # Gold explanations from CSV
    gold_map = {}
    with open(csv_path, newline="", encoding="utf-8") as csvfile:
        for row in csv.DictReader(csvfile):
            title = row.get("Question_Title")
            analysis = row.get("Analysis")
            if title and analysis:
                gold_map[title] = analysis

    output = {}

    for title in explanations_data.keys():
        print(f"\nProcessing gold EE for: {title}")

        case_concepts = concepts_data.get(title)
        if not isinstance(case_concepts, dict):
            print(" -> skipped (no concept entry)")
            continue

        concept_names = get_concept_names(case_concepts)
        if not concept_names:
            print(" -> skipped (no extracted concepts)")
            continue

        gold_expl = gold_map.get(title)
        if not isinstance(gold_expl, str):
            print(" -> skipped (no gold explanation)")
            continue

        concepts_with_values_block = build_concepts_with_values_block(case_concepts)

        importance = detect_implied_concepts(
            explanation=gold_expl,
            concept_names=concept_names,
            concepts_with_values_block=concepts_with_values_block,
        )

        output[title] = {
            "original_importance": importance
        }

    with open(output_json_path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)

    print("\n✓ Written gold EE importance scores →", output_json_path)


# ===============================
# ENTRY POINT
# ===============================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--explanations",
        default="../d_EE_calc_and_viz/explanations/explanations_magistral.json",
    )
    parser.add_argument(
        "--concepts",
        default="../b_building_counterfactuals/alt_values_and_counterfactuals_json/legal_concepts_with_counterfactuals_magistral.json",
    )
    parser.add_argument(
        "--csv",
        default="path/to/questions.csv",
    )
    parser.add_argument(
        "--output",
        default="explanation_mentions_gold/gold_explanation_EE_magistral.json",
    )
    args = parser.parse_args()

    process_gold_explanations(
        args.explanations,
        args.concepts,
        args.csv,
        args.output,
    )
