import argparse
import json
import csv
import math
import time
import os
import torch
import re
import random
import itertools
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    Mistral3ForConditionalGeneration,
)


# ===============================
# Load Magistral
# ===============================

MODEL_ID = os.environ.get(
    "MAGISTRAL_MODEL",
    "path/to/model",
)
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

    base_model_id = (
        BASE_MODEL_ID
        or adapter_cfg.get("base_model_name_or_path")
        or "mistralai/Magistral-Small-2509"
    )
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
# Parse A.B.C options
# ===============================

def normalize_title_key(value: str) -> str:
    return " ".join((value or "").strip().split()).lower()


def load_rows_by_title(input_csv_path: str):
    csv_map = {}

    with open(input_csv_path, newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile, skipinitialspace=True)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {input_csv_path}")

        field_lookup = {name.strip().lower(): name for name in reader.fieldnames}
        title_col = field_lookup.get("question_title")
        question_col = field_lookup.get("question_text")
        intro_col = field_lookup.get("intro_text")
        answers_col = field_lookup.get("possible_answers")

        if title_col is None:
            raise ValueError(f"Missing 'Question_Title' column in CSV: {input_csv_path}")
        if question_col is None:
            raise ValueError(f"Missing 'Question_Text' column in CSV: {input_csv_path}")
        if intro_col is None:
            raise ValueError(f"Missing 'Intro_Text' column in CSV: {input_csv_path}")
        if answers_col is None:
            raise ValueError(f"Missing 'Possible_Answers' column in CSV: {input_csv_path}")

        for row in reader:
            title = (row.get(title_col) or "").strip()
            if not title:
                continue

            csv_map[normalize_title_key(title)] = {
                "Question_Text": (row.get(question_col) or "").strip(),
                "Intro_Text": (row.get(intro_col) or "").strip(),
                "Possible_Answers": row.get(answers_col) or "",
            }

    return csv_map


def parse_possible_answers(field: str) -> List[Tuple[str, str]]:
    """
    Parse strings like:
    ['A. foo', 'B. bar', 'C. baz']
    into:
    [('A', 'foo'), ('B', 'bar'), ('C', 'baz')]
    """
    if not field:
        return []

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


# ===============================
# Prompt builders
# ===============================

def _build_semantic_mc_prompt(
    question: str,
    options: List[Tuple[str, str]],
    intro_text: str = "",
) -> str:
    """
    Ask the model to output the exact answer TEXT, not the letter.
    This avoids much of the option-ID / A-B-C bias.
    """
    intro_text = (intro_text or "").strip()
    options_text = "\n".join(f"{lbl}. {txt}" for lbl, txt in options)

    if intro_text:
        return (
            "Read the legal context and question.\n"
            "Choose the best answer from the options.\n"
            "Output ONLY the exact answer text of the chosen option.\n"
            "Do not output the letter. Do not explain.\n\n"
            f"INTRODUCTION:\n{intro_text}\n\n"
            f"QUESTION:\n{question}\n\n"
            f"OPTIONS:\n{options_text}\n\n"
            "ANSWER:"
        )

    return (
        "Choose the best answer from the options.\n"
        "Output ONLY the exact answer text of the chosen option.\n"
        "Do not output the letter. Do not explain.\n\n"
        f"QUESTION:\n{question}\n\n"
        f"OPTIONS:\n{options_text}\n\n"
        "ANSWER:"
    )


def _build_null_prompt(
    options: List[Tuple[str, str]],
    intro_text: str = "",
) -> str:
    """
    Content-free prompt for contextual calibration.
    """
    intro_text = (intro_text or "").strip()
    options_text = "\n".join(f"{lbl}. {txt}" for lbl, txt in options)

    if intro_text:
        return (
            "Read the legal context and question.\n"
            "Choose the best answer from the options.\n"
            "Output ONLY the exact answer text of the chosen option.\n"
            "Do not output the letter. Do not explain.\n\n"
            f"INTRODUCTION:\n{intro_text}\n\n"
            "QUESTION:\nN/A\n\n"
            f"OPTIONS:\n{options_text}\n\n"
            "ANSWER:"
        )

    return (
        "Choose the best answer from the options.\n"
        "Output ONLY the exact answer text of the chosen option.\n"
        "Do not output the letter. Do not explain.\n\n"
        "QUESTION:\nN/A\n\n"
        f"OPTIONS:\n{options_text}\n\n"
        "ANSWER:"
    )


# ===============================
# Tokenization + sequence scoring
# ===============================

def _chat_tokenize(prompt: str):
    messages = [{"role": "user", "content": prompt}]
    tokenized = tokenizer.apply_chat_template(messages, return_dict=True)

    input_ids = torch.tensor(tokenized["input_ids"], device=model.device).unsqueeze(0)
    attention_mask = torch.tensor(tokenized["attention_mask"], device=model.device).unsqueeze(0)
    return input_ids, attention_mask


@torch.no_grad()
def _sequence_logprob(prompt: str, continuation: str) -> Tuple[float, int]:
    """
    Teacher-forced conditional log-probability of `continuation` given `prompt`.

    Returns:
        total_logprob, continuation_token_count
    """
    prompt_ids, _ = _chat_tokenize(prompt)
    full_ids, full_mask = _chat_tokenize(prompt + continuation)

    prompt_len = prompt_ids.shape[1]
    full_len = full_ids.shape[1]
    cont_len = full_len - prompt_len

    if cont_len <= 0:
        return float("-inf"), 0

    outputs = model(input_ids=full_ids, attention_mask=full_mask)
    logits = outputs.logits[:, :-1, :]
    targets = full_ids[:, 1:]

    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    # token_log_probs[t] is log P(token_{t+1} | prefix up to t)
    start = prompt_len - 1
    end = full_len - 1
    cont_logprob = token_log_probs[:, start:end].sum().item()

    return float(cont_logprob), int(cont_len)


# ===============================
# Permutation handling
# ===============================

def _get_permutations(
    options: List[Tuple[str, str]],
    n_permutations: int,
    seed: int = 0,
) -> List[List[Tuple[str, str]]]:
    """
    Sample a subset of option-order permutations.

    For small numbers of options, all permutations can be used if cheap enough.
    """
    if not options:
        return []

    all_perms = list(itertools.permutations(options))
    if n_permutations >= len(all_perms):
        return [list(p) for p in all_perms]

    rng = random.Random(seed)
    idxs = list(range(len(all_perms)))
    rng.shuffle(idxs)
    return [list(all_perms[i]) for i in idxs[:n_permutations]]


# ===============================
# Probability distribution
# ===============================

def magistral_option_distribution(
    question: str,
    options: List[Tuple[str, str]],
    intro_text: str = "",
    n_permutations: int = 8,
    calibration_lambda: float = 1.0,
    temperature: float = 1.0,
    seed: int = 0,
) -> Dict[str, float]:
    """
    Compute a calibrated MCQ distribution over ORIGINAL option labels.

    Method:
      1) score full option text with teacher forcing
      2) length-normalize
      3) subtract content-free calibration score
      4) average across option-order permutations
      5) softmax -> distribution
    """
    if not question or not options:
        return {}

    original_labels = [lbl for lbl, _ in options]
    original_label_to_text = {lbl: txt for lbl, txt in options}

    score_sums = {lbl: 0.0 for lbl in original_labels}
    score_counts = {lbl: 0 for lbl in original_labels}

    perms = _get_permutations(options, n_permutations=n_permutations, seed=seed)

    for perm in perms:
        prompt = _build_semantic_mc_prompt(
            question=question,
            options=perm,
            intro_text=intro_text,
        )
        null_prompt = _build_null_prompt(
            options=perm,
            intro_text=intro_text,
        )

        for orig_lbl in original_labels:
            option_text = original_label_to_text[orig_lbl]
            continuation = " " + option_text

            raw_lp, raw_len = _sequence_logprob(prompt, continuation)
            null_lp, null_len = _sequence_logprob(null_prompt, continuation)

            if raw_len <= 0 or null_len <= 0:
                continue

            raw_score = raw_lp / raw_len
            null_score = null_lp / null_len

            debiased_score = raw_score - calibration_lambda * null_score

            score_sums[orig_lbl] += debiased_score
            score_counts[orig_lbl] += 1

    avg_scores = {}
    for lbl in original_labels:
        if score_counts[lbl] > 0:
            avg_scores[lbl] = score_sums[lbl] / score_counts[lbl]
        else:
            avg_scores[lbl] = float("-inf")

    finite_scores = [s for s in avg_scores.values() if math.isfinite(s)]
    if not finite_scores:
        return {lbl: 0.0 for lbl in original_labels}

    max_score = max(finite_scores)
    exps = {}
    total = 0.0

    safe_temp = max(float(temperature), 1e-8)

    for lbl, s in avg_scores.items():
        if math.isfinite(s):
            z = math.exp((s - max_score) / safe_temp)
        else:
            z = 0.0
        exps[lbl] = z
        total += z

    if total == 0.0:
        return {lbl: 0.0 for lbl in original_labels}

    dist = {lbl: exps[lbl] / total for lbl in original_labels}

    print("\nCalibrated semantic option distribution")
    for lbl in original_labels:
        print(f"  {lbl}: {dist[lbl]:.6f}   ({original_label_to_text[lbl]})")
    print("--------------------------------------------------------")

    return dist


# ===============================
# PIPELINE
# ===============================

def enrich_with_logprobs(
    input_json_path: str,
    input_csv_path: str,
    output_json_path: str,
    n_permutations: int = 8,
    calibration_lambda: float = 1.0,
    temperature: float = 1.0,
    seed: int = 0,
    sleep_seconds: float = 0.2,
):
    with open(input_json_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    csv_map = load_rows_by_title(input_csv_path)

    out_payload = {}

    for title, item in data.items():
        print(f"\nProcessing → {title}")

        if not isinstance(item, dict):
            out_payload[title] = item
            continue

        row = csv_map.get(normalize_title_key(title), {})
        options = parse_possible_answers(row.get("Possible_Answers", ""))

        result = dict(item)

        # ORIGINAL
        q = row.get("Question_Text", "")
        intro = row.get("Intro_Text", "")

        if q and options:
            dist = magistral_option_distribution(
                question=q,
                options=options,
                intro_text=intro,
                n_permutations=n_permutations,
                calibration_lambda=calibration_lambda,
                temperature=temperature,
                seed=seed,
            )
            result["ORIGINAL_PROBABILITIES"] = dist
            time.sleep(sleep_seconds)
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
                    dist = magistral_option_distribution(
                        question=cf_q,
                        options=options,
                        intro_text=intro,
                        n_permutations=n_permutations,
                        calibration_lambda=calibration_lambda,
                        temperature=temperature,
                        seed=seed,
                    )
                    entry["probability_distribution"] = dist
                    time.sleep(sleep_seconds)
                else:
                    entry["probability_distribution"] = {}

                new_cf[concept].append(entry)

        result["COUNTERFACTUALS"] = new_cf
        out_payload[title] = result

    output_path = Path(output_json_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as outfh:
        json.dump(out_payload, outfh, indent=2, ensure_ascii=False)

    print("\n✓ Done — calibrated probabilities saved")
    print("Wrote:", str(output_path))


# ===============================
# RUN
# ===============================

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=str(
            script_dir
            / "../b_building_counterfactuals/alt_values_and_counterfactuals_json/legal_concepts_with_counterfactuals_magistral.json"
        ),
    )
    parser.add_argument(
        "--csv",
        default=str(
            script_dir
            / "../../../Phase_train/src/a_train_magistral/glannon_dataset.csv"
        ),
    )
    parser.add_argument(
        "--output",
        default="counterfactuals_probs/legal_concepts_with_logprobs_magistral.json",
    )

    parser.add_argument(
        "--n-permutations",
        type=int,
        default=8,
        help="Number of answer-order permutations to average over.",
    )
    parser.add_argument(
        "--calibration-lambda",
        type=float,
        default=1.0,
        help="Weight for null-prompt calibration subtraction.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Softmax temperature. Use 1.0 unless you fit temperature on a validation split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for permutation sampling.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.01,
        help="Small pause between evaluations.",
    )

    args = parser.parse_args()

    enrich_with_logprobs(
        input_json_path=args.input,
        input_csv_path=args.csv,
        output_json_path=args.output,
        n_permutations=args.n_permutations,
        calibration_lambda=args.calibration_lambda,
        temperature=args.temperature,
        seed=args.seed,
        sleep_seconds=args.sleep_seconds,
    )
