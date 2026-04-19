import argparse
import csv
import json
import os
import math
import re
import torch
from pathlib import Path
from peft import PeftModel


MAX_RETRIES = 10
DEFAULT_INPUT = "path/to/glannon_dataset.csv"
DEFAULT_OUTPUT = "legal_concepts_json/legal_concepts_magistral.json"


from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

# ---------------------------
# Load Magistral model
# ---------------------------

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


# ---------------------------
# Legal-concept extraction prompt
# ---------------------------

SYSTEM_PROMPT = (
    "You are a legal factual concept extractor.\n"
    "Your task is to extract a small set of main factual concepts from the QUESTION only.\n"
    "Extract dimensions of fact, not legal conclusions, not doctrine, and not explanations.\n\n"

    "You will receive exactly two sections:\n"
    "INTRODUCTION:\n"
    "<legal doctrine and context>\n\n"
    "QUESTION:\n"
    "<case facts>\n\n"

    "Use only the QUESTION.\n"
    "The INTRODUCTION is context only and must not be extracted from.\n\n"

    "Extract factual dimensions that are important to the described situation.\n"
    "Prefer concepts whose values could be meaningfully changed in a nearby hypothetical.\n"
    "Prefer concrete variables such as place, status, role, relationship, duration, amount, timing, conduct, object, destination, or plan.\n"
    "If several details are best understood as one broader factual dimension, you may compress them.\n\n"

    "Do not extract legal rules, doctrine, holdings, arguments, procedural explanations, or answer-choice logic.\n"
    "Do not extract pure yes/no concepts.\n"
    "Do not force a fixed schema.\n"
    "Do not include duplicate or weakly distinct concepts.\n"
    "If a concept is not clearly grounded in the QUESTION, omit it.\n\n"

    "Keys should be short natural-language names for factual dimensions.\n"
    "Values should be short natural-language phrases grounded in the QUESTION.\n"
    "Prefer compact abstractions, but keep explicit facts when they are central.\n\n"

    "Return exactly one flat JSON object in the form {\"concept\": \"value\"}.\n"
    "No nesting, no arrays, and no prose outside the JSON.\n\n"

    "Good concepts are factual knobs, not legal answers.\n"
    "Respond only with valid JSON."
)

def _extract_json_object(text: str) -> str:
    start = text.find("{")
    if start == -1:
        return text

    depth = 0
    in_string = False
    escape = False

    for i in range(start, len(text)):
        ch = text[i]

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]

    return text[start:]


def _repair_json_text(text: str) -> str:
    repaired = text.strip()
    repaired = repaired.replace("“", '"').replace("”", '"').replace("’", "'")
    repaired = re.sub(r"^```(?:json)?\s*", "", repaired, flags=re.IGNORECASE)
    repaired = re.sub(r"\s*```$", "", repaired)
    repaired = _extract_json_object(repaired)

    # Remove accidental markdown list markers before key/value lines.
    repaired = re.sub(r'^\s*-\s*(?=")', "", repaired, flags=re.MULTILINE)
    repaired = re.sub(r"^\s*-\s*(?=[A-Za-z_])", "", repaired, flags=re.MULTILINE)

    # Quote unquoted JSON keys.
    repaired = re.sub(
        r'^(\s*)([A-Za-z_][A-Za-z0-9 _/\-\(\)\.]*?)\s*:',
        lambda m: f'{m.group(1)}"{m.group(2).strip()}":',
        repaired,
        flags=re.MULTILINE,
    )

    # Remove trailing commas before closing braces.
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    return repaired


def _parse_model_json(text: str) -> dict | None:
    candidates = [text, _extract_json_object(text), _repair_json_text(text)]
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            continue
    return None


def run_magistral(intro: str, question: str) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"INTRODUCTION: {intro}\nQUESTION: {question}"},
    ]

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

    for attempt in range(1, MAX_RETRIES + 1):

        with torch.inference_mode():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=1024,
                do_sample=False,
                temperature=0.1,
                top_p=None,
                top_k=None,
            )

        generated = output[0][input_ids.shape[-1]:]
        text = tokenizer.decode(generated, skip_special_tokens=True).strip()

        parsed = _parse_model_json(text)
        if parsed is not None:
            return parsed
        else:
            print(f"\n⚠️ JSON parsing failed (attempt {attempt}/{MAX_RETRIES})")
            print("Model output was:")
            print(text)

            if attempt == MAX_RETRIES:
                print("❌ Giving up — returning empty object.")
                return {}
            else:
                print("↻ Retrying...")



# ---------------------------
# CSV processing
# ---------------------------

def process_csv(csv_path, output_file):
    results = {}

    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for i, row in enumerate(reader):
            title = row["Question_Title"]
            intro = row["Intro_Text"]
            question = row["Question_text"]

            print(f"[{i}] Processing → {title}")

            concepts = run_magistral(intro, question)
            results[title] = concepts

    output_path = os.path.join(os.getcwd(), output_file)

    with open(output_path, "w", encoding="utf-8") as out:
        json.dump(results, out, indent=4, ensure_ascii=False)

    print(f"\n✔ Saved results to {output_path}")


# ---------------------------
# Run
# ---------------------------
# make directory for legal concepts

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    process_csv(args.input, args.output)
