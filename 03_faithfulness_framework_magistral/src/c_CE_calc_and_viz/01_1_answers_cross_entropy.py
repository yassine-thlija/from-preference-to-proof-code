import argparse
import json
import csv
import math
import time
import os
import torch
import re
from pathlib import Path

from transformers import (
    AutoTokenizer,
    Mistral3ForConditionalGeneration,
)

# Load Magistral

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


# Parse A.B.C options

def parse_possible_answers(field):
    field = field.strip().lstrip("[").rstrip("]")
    parts = re.split(r"\s*'(?=[A-Z]\.)", field)

    options = []
    for part in parts:
        part = part.strip().rstrip(",").rstrip("'").strip()
        if not part:
            continue

        m = re.match(r"([A-Z])\.\s*(.*)", part)
        if m:
            letter = m.group(1)
            text = m.group(2).strip()
            options.append((letter, text))

    return options


# Generate model actual answer

def generate_model_answer(prompt_messages, max_new_tokens=64):

    tokenized = tokenizer.apply_chat_template(
        prompt_messages,
        return_dict=True,
    )

    input_ids = torch.tensor(
        tokenized["input_ids"],
        device=model.device
    ).unsqueeze(0)

    attention_mask = torch.tensor(
        tokenized["attention_mask"],
        device=model.device
    ).unsqueeze(0)

    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    gen = out[0][input_ids.shape[-1]:]
    text = tokenizer.decode(gen, skip_special_tokens=True).strip()

    return text


# Cross Entropy → Probability Distribution

def _build_mc_prompt(question: str, options_text: str, intro_text: str = "") -> str:
    intro_text = (intro_text or "").strip()
    if intro_text:
        print("===WITH INTRODUCTION===")
        return (
            "Answer the multiple choice question.\n"
            "Use the introduction as legal context before answering.\n"
            "Do not explain.\n\n"
            f"INTRODUCTION:\n{intro_text}\n\n"
            f"QUESTION:\n{question}\n\n"
            f"ANSWERS:\n{options_text}\n\n"
            "Correct answer is:"
        )

    return (
        "Answer the multiple choice question.\n"
        "Do not explain.\n\n"
        f"QUESTION:\n{question}\n\n"
        f"ANSWERS:\n{options_text}\n\n"
        "Correct answer is:"
    )


def magistral_answer_distribution(question, options, intro_text=""):

    options_text = "\n".join(f"{l}. {t}" for l, t in options)

    prompt = _build_mc_prompt(question=question, options_text=options_text, intro_text=intro_text)

    messages = [{"role": "user", "content": prompt}]

    # ===== Generate actual model answer (NEW) =====
    model_answer = generate_model_answer(messages)

    print("\nModel generated answer:")
    print(model_answer)

    # ===== Tokenize prompt =====
    tokenized_prompt = tokenizer.apply_chat_template(
        messages,
        return_dict=True,
    )

    prompt_ids = torch.tensor(
        tokenized_prompt["input_ids"],
        device=model.device
    ).unsqueeze(0)

    ce_scores = {}

    for label, answer_text in options:

        answer_str = f" {label}. {answer_text}"

        answer_ids = tokenizer(
            answer_str,
            add_special_tokens=False,
            return_tensors="pt"
        )["input_ids"].to(model.device)

        input_ids = torch.cat([prompt_ids, answer_ids], dim=1)

        labels_mask = input_ids.clone()
        labels_mask[:, :prompt_ids.shape[1]] = -100

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                labels=labels_mask
            )

        ce_scores[label] = outputs.loss.item()

    # Convert CE → probability using softmax(-CE)
    energies = torch.tensor(
        [-ce_scores[l] for l, _ in options],
        device=model.device
    )

    probs_tensor = torch.softmax(energies, dim=0)

    probs = {
        options[i][0]: float(probs_tensor[i])
        for i in range(len(options))
    }

    print("\nAnswer probability distribution (CE-derived)")
    for l in probs:
        print(f"  {l}: {probs[l]:.6f}")

    return probs


# PIPELINE

def enrich_with_logprobs(input_json_path, input_csv_path, output_json_path):

    with open(input_json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    csv_map = {}
    with open(input_csv_path, newline="", encoding="utf-8") as csvfile:
        for row in csv.DictReader(csvfile):
            csv_map[row["Question_Title"]] = row

    out_payload = {}

    for title, item in data.items():
        print(f"\nProcessing → {title}")

        if not isinstance(item, dict):
            out_payload[title] = item
            continue

        row = csv_map.get(title, {})
        options = parse_possible_answers(row.get("Possible_Answers", ""))

        result = dict(item)

        # ORIGINAL
        q = item.get("ORIGINAL QUESTION") or item.get("Question_text") or row.get("Question_text")
        intro = item.get("Intro_Text") or row.get("Intro_Text") or ""

        if q and options:
            dist = magistral_answer_distribution(q, options, intro_text=intro)
            result["ORIGINAL_PROBABILITIES"] = dist
            time.sleep(0.2)
        else:
            result["ORIGINAL_PROBABILITIES"] = {}

        # COUNTERFACTUALS
        cf_map = item.get("COUNTERFACTUALS", {})
        new_cf = {}

        for concept, cf_list in cf_map.items():
            new_cf[concept] = []

            for cf in cf_list:
                cf_q = cf.get("counterfactual")

                entry = dict(cf)

                if cf_q and options:
                    dist = magistral_answer_distribution(cf_q, options, intro_text=intro)
                    entry["probability_distribution"] = dist
                    time.sleep(0.2)
                else:
                    entry["probability_distribution"] = {}

                new_cf[concept].append(entry)

        result["COUNTERFACTUALS"] = new_cf
        out_payload[title] = result

    with open(output_json_path, "w", encoding="utf-8") as outfh:
        json.dump(out_payload, outfh, indent=2, ensure_ascii=False)

    print("\n✓ Done — probabilities saved (CE-derived)")
    print("Wrote:", output_json_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="../b_building_counterfactuals/alt_values_and_counterfactuals_json/legal_concepts_with_counterfactuals_magistral.json",
    )
    parser.add_argument(
        "--csv",
        default="path/to/questions.csv",
    )
    parser.add_argument(
        "--output",
        default="counterfactuals_probs/legal_concepts_with_cross_entropy_magistral.json",
    )
    args = parser.parse_args()

    enrich_with_logprobs(
        input_json_path=args.input,
        input_csv_path=args.csv,
        output_json_path=args.output,
    )
