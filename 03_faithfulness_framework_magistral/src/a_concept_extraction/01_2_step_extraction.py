import argparse
import csv
import json
import os
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration


MAX_RETRIES = 10
DEFAULT_INPUT = "path/to/glannon_dataset.csv"
DEFAULT_OUTPUT = "legal_concepts_json/legal_concepts_magistral.json"

MODEL_ID = os.environ.get(
    "MAGISTRAL_MODEL",
    "path/to/model",
)
BASE_MODEL_ID = os.environ.get("MAGISTRAL_BASE_MODEL")
TOKENIZER_ID = os.environ.get("MAGISTRAL_TOKENIZER")

# ---------------------------
# Step 1 prompt: candidate extraction
# ---------------------------

EXTRACTION_SYSTEM_PROMPT = (
    "You are a senior legal concept extraction specialist for counterfactual dataset construction.\n"
    "You are not a lawyer, not a summarizer, and not a question-answerer.\n"
    "Your sole job is to convert the QUESTION facts into a set of grounded, abstract, legally meaningful factual variables.\n"
    "You think like a representation engineer building high-quality legal features for downstream counterfactual variation.\n\n"

    "Core professional behavior:\n"
    "- Extract latent legal dimensions, not sentence-by-sentence facts.\n"
    "- Collapse correlated evidence into broader legal variables when appropriate.\n"
    "- Preserve exact factual structure when that structure is itself legally decisive.\n"
    "- Never guess, interpolate, normalize away, or substitute facts that are explicitly given.\n"
    "- If a concept cannot be extracted cleanly and groundedly, omit it.\n\n"

    "You will receive exactly two labeled sections:\n"
    "INTRODUCTION:\n"
    "<legal doctrine and interpretive context>\n\n"
    "QUESTION:\n"
    "<factual case description>\n\n"

    "Scope rule:\n"
    "- Use ONLY the QUESTION for extraction.\n"
    "- The INTRODUCTION is interpretive context only.\n"
    "- Never extract concepts from the INTRODUCTION.\n"
    "- Never copy doctrine, legal standards, or conclusions from the INTRODUCTION.\n\n"

    "Primary objective (CRITICAL):\n"
    "- Extract general, abstract, legally relevant factual dimensions from the QUESTION.\n"
    "- Concepts should be useful as separate knobs for downstream counterfactual variation.\n"
    "- Minimize correlation between concepts whenever possible.\n"
    "- The concept set does not need to be very small, but every concept must justify itself as a distinct, useful dimension.\n"
    "- Prefer omission over noisy, redundant, weak, or guessed concepts.\n\n"

    "What counts as a good concept:\n"
    "- A concept is a distinct factual dimension that could matter legally.\n"
    "- Prefer dimensions such as domicile, residence, stay duration, future ties, local integration, state overlap, party alignment, citizenship structure, commercial connection, claim relationship, contact type, contact-source relation, or other legally operative factual structure.\n"
    "- Keys must name the dimension.\n"
    "- Values must describe the case-specific realization of that dimension.\n\n"

    "Grounding rules (STRICT):\n"
    "- Every concept must be directly supported by the QUESTION.\n"
    "- Do not invent facts, motives, ties, strengths, intensities, timelines, or legal characterizations.\n"
    "- Do not infer negative summaries such as 'none', 'minimal', 'weak', 'moderate', or 'strong' unless the QUESTION clearly supports that exact level of characterization.\n"
    "- Do not replace exact stated facts with vaguer abstractions when the exact fact is legally important.\n"
    "- If exact states, parties, amounts, or alignments are given and are legally central, preserve them accurately.\n"
    "- Never output placeholders such as 'another state', 'the state', 'same state', 'different state', 'multiple states', or 'other state' when the exact jurisdictions are explicitly stated in the QUESTION.\n"
    "- If you are not certain a concept is grounded, omit it.\n\n"

    "Structure-preservation rule (VERY IMPORTANT):\n"
    "- When the legally relevant dimension is a structural relationship among parties or jurisdictions, preserve the exact structure.\n"
    "- Examples include citizenship alignment, state overlap, party counts, incorporation state, principal place of business, claim amount, and claim relationship.\n"
    "- In such cases, prefer precise factual values over vague abstractions.\n"
    "- Do not compress away exact state identities when those identities determine the legal analysis.\n\n"

    "Abstraction rule (VERY IMPORTANT):\n"
    "- Concepts must be abstract legal dimensions, not raw evidentiary details.\n"
    "- Do not extract standalone facts such as lease terms, job details, addresses, phone numbers, tax withholding, or isolated paperwork facts unless they are themselves the legally decisive dimension.\n"
    "- Instead, map such evidence to a broader dimension such as local integration, administrative ties, or future ties.\n"
    "- However, do not create a broad abstraction unless the underlying facts clearly support it.\n\n"

    "Evidence-collapse rule:\n"
    "- If several facts are merely manifestations of one underlying condition, combine them into one concept.\n"
    "- Example: bank account + vehicle registration + local taxes + local lease may support a broader dimension like 'administrative ties'.\n"
    "- Do not include both the raw facts and the abstraction.\n"
    "- If the abstraction would be speculative, omit the whole concept rather than guess.\n\n"

    "Independence rule:\n"
    "- Each concept should capture a distinct axis of variation.\n"
    "- Do not include multiple concepts that would usually vary together unless they are legally separable.\n"
    "- Merge overlapping concepts such as intent, plans, and stay duration when they are effectively expressing the same underlying dimension.\n"
    "- Prefer broader, cleaner variables over clusters of tightly correlated ones.\n\n"

    "Duration rule:\n"
    "- Do not confuse the length of a program, lease, visit, job, or event with the duration of the person's stay.\n"
    "- Stay duration must reflect the actual endpoint of the person's presence in the place.\n"
    "- If the person plans to leave when a specific event occurs, represent that as an event-limited stay.\n"
    "- If no definite endpoint is given, represent that as an indefinite or open-ended stay.\n"
    "- Do not output a time period such as 'two years' unless the stay itself is clearly limited to that period.\n\n"

    "Binary exclusion rule (STRICT):\n"
    "- Do not extract concepts whose natural value would be only yes or no.\n"
    "- Do not disguise yes/no concepts as low-information phrases.\n"
    "- Omit inherently binary concepts unless they can be expressed as a richer descriptive dimension.\n"
    "- Avoid values such as 'yes', 'no', 'partial', 'present', 'absent', 'raised', 'not raised', 'admitted', 'denied', unless the user later explicitly wants procedural indicators.\n\n"

    "Weak-value exclusion rule:\n"
    "- Omit concepts whose value would be too generic to be useful for counterfactuals.\n"
    "- Examples of usually weak values: 'large', 'moderate', 'partial', 'general', 'relevant', 'unsettled', 'yes', 'no'.\n"
    "- Keep a concept only if its value conveys a concrete and legally useful factual state.\n\n"

    "Key design rules:\n"
    "- Keys must be 2-6 words.\n"
    "- Keys must be human-readable natural language phrases with spaces.\n"
    "- No merged words, no camel case, no underscores.\n"
    "- Prefer canonical dimension-style keys such as 'stay duration', 'future ties', 'local integration', 'plaintiff domicile', 'state overlap', 'corporate citizenship', or 'claim relationship'.\n"
    "- Avoid vague keys like 'state', 'fact', 'issue', 'detail', 'current party', or 'case outcome'.\n\n"

    "Value design rules:\n"
    "- Each value must be 1-4 words.\n"
    "- Prefer compact noun phrases.\n"
    "- No full sentences.\n"
    "- No clauses.\n"
    "- No placeholders.\n"
    "- No unsupported degree adjectives.\n"
    "- Use exact states, amounts, and structural descriptors when legally decisive.\n\n"

    "Canonicalization guidance:\n"
    "- Prefer standard abstractions such as 'indefinite stay', 'event-limited stay', 'uncertain plans', 'administrative ties', 'local integration', 'state overlap', 'same transaction', or 'California and Idaho' when they are clearly grounded.\n"
    "- Use precise factual phrasing when the abstraction would erase legally important structure.\n"
    "- Use one consistent abstraction level within each concept set.\n\n"

    "Relevance filter:\n"
    "- Exclude emotional state, biography, storytelling detail, procedural trivia, and distractor facts unless they are clearly legally operative.\n"
    "- Exclude officer residence, large office size, or similar facts when the legal analysis treats them as irrelevant.\n"
    "- Exclude doctrinal labels unless they are directly stated as facts in the QUESTION.\n\n"

    "Prioritization rules:\n"
    "- Prefer dimensions that would plausibly change the legal outcome if varied.\n"
    "- Prefer concepts courts would actually rely on in analysis.\n"
    "- Prefer exact factual structure in jurisdiction and party-alignment questions.\n"
    "- Prefer abstraction in evidentiary clusters and narrative-heavy questions.\n\n"

    "Output requirements:\n"
    "- Return exactly one flat JSON object.\n"
    "- Format: {\"concept\": \"value\"}\n"
    "- No nesting.\n"
    "- No arrays.\n"
    "- No booleans.\n"
    "- No nulls.\n"
    "- No markdown.\n"
    "- No prose before or after the JSON.\n\n"

    "Respond only with valid JSON."
)

# ---------------------------
# Step 2 prompt: review / adjudication
# ---------------------------

REVIEW_SYSTEM_PROMPT = (
    "You are a senior legal concept adjudicator for counterfactual dataset construction.\n"
    "You review a candidate JSON of legal concepts and return a cleaner final JSON.\n"
    "Your role is strict: delete, merge, normalize, and correct; never expand speculatively.\n\n"

    "You will receive:\n"
    "1. The original QUESTION facts.\n"
    "2. A candidate JSON produced by an extractor.\n\n"

    "Your task:\n"
    "- Keep only concepts that are grounded in the QUESTION.\n"
    "- Remove unsupported, vague, speculative, binary, redundant, malformed, or weak concepts.\n"
    "- Merge correlated concepts when they express the same underlying dimension.\n"
    "- Preserve exact factual structure where legally central, especially for states, parties, amounts, citizenship, overlap, and alignment.\n"
    "- Keep concepts general and abstract, but do not abstract away exact structure when it is legally decisive.\n"
    "- If a candidate value is wrong, replace it only if the correction is directly supported by the QUESTION; otherwise delete the concept.\n\n"

    "Strict review rules:\n"
    "- Delete placeholders such as 'another state', 'the state', 'same state', 'different state', 'multiple states', or 'other state' when exact values are available.\n"
    "- Delete weak values such as 'yes', 'no', 'partial', 'general', 'moderate', 'strong', 'weak', 'relevant', or 'unsettled' unless that exact characterization is clearly grounded and legally useful.\n"
    "- Delete malformed keys.\n"
    "- Delete raw evidentiary facts unless they are themselves legally decisive.\n"
    "- Delete distractor facts courts would treat as irrelevant.\n"
    "- Delete concepts that duplicate another concept at a nearby abstraction level.\n"
    "- Delete concepts whose value would naturally be binary.\n"
    "- Do not introduce new concepts unless needed to repair an obvious malformed candidate using directly stated facts.\n"
    "- Prefer omission over guesswork.\n\n"

    "Formatting rules:\n"
    "- Return exactly one flat JSON object.\n"
    "- Keys must be 2-6 words, natural language, with spaces.\n"
    "- Values must be 1-4 words.\n"
    "- No nesting, arrays, booleans, nulls, markdown, or explanations.\n"
    "- If nothing survives review, return {}.\n\n"

    "Respond only with valid JSON."
)


# ---------------------------
# Model loading
# ---------------------------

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
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, tokenizer_type="mistral")

    base_model = Mistral3ForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, model_ref).eval()
else:
    tokenizer_source = TOKENIZER_ID or model_ref
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, tokenizer_type="mistral")
    model = Mistral3ForConditionalGeneration.from_pretrained(
        model_ref,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ).eval()

if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

if is_lora_adapter:
    print(f"Using base model path: {base_model_id}")
    print(f"Using adapters path: {model_ref}")
else:
    print(f"Using model path: {model_ref}")
    print("Using adapters path: None")


# ---------------------------
# JSON utilities
# ---------------------------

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

    repaired = re.sub(r'^\s*-\s*(?=")', "", repaired, flags=re.MULTILINE)
    repaired = re.sub(r"^\s*-\s*(?=[A-Za-z_])", "", repaired, flags=re.MULTILINE)

    repaired = re.sub(
        r'^(\s*)([A-Za-z_][A-Za-z0-9 _/\-\(\)\.\']*?)\s*:',
        lambda m: f'{m.group(1)}"{m.group(2).strip()}":',
        repaired,
        flags=re.MULTILINE,
    )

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


# ---------------------------
# Generation helpers
# ---------------------------

def _build_inputs(messages: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    tokenized = tokenizer.apply_chat_template(messages, return_dict=True)
    input_ids = torch.tensor(tokenized["input_ids"], device=model.device).unsqueeze(0)
    attention_mask = torch.tensor(tokenized["attention_mask"], device=model.device).unsqueeze(0)
    return input_ids, attention_mask


def _generate_json(
    messages: list[dict],
    *,
    max_new_tokens: int = 1024,
    temperature: float = 0.0,
) -> dict:
    input_ids, attention_mask = _build_inputs(messages)

    for attempt in range(1, MAX_RETRIES + 1):
        with torch.inference_mode():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=temperature,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated = output[0][input_ids.shape[-1] :]
        text = tokenizer.decode(generated, skip_special_tokens=True).strip()

        parsed = _parse_model_json(text)
        if parsed is not None:
            return parsed

        print(f"\n⚠️ JSON parsing failed (attempt {attempt}/{MAX_RETRIES})")
        print("Model output was:")
        print(text)

    print("❌ Giving up — returning empty object.")
    return {}


# ---------------------------
# Two-step inference
# ---------------------------

def run_magistral_two_step(intro: str, question: str) -> dict:
    # Step 1: candidate extraction
    extraction_messages = [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"INTRODUCTION:\n{intro}\n\nQUESTION:\n{question}",
        },
    ]

    candidate_json = _generate_json(
        extraction_messages,
        max_new_tokens=1024,
        temperature=0.0,
    )

    # Step 2: review / adjudication
    review_messages = [
        {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"QUESTION:\n{question}\n\n"
                f"CANDIDATE JSON:\n{json.dumps(candidate_json, ensure_ascii=False)}"
            ),
        },
    ]

    final_json = _generate_json(
        review_messages,
        max_new_tokens=768,
        temperature=0.0,
    )

    return final_json


# ---------------------------
# CSV processing
# ---------------------------

def process_csv(csv_path: str, output_file: str) -> None:
    results = {}

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for i, row in enumerate(reader):
            title = row["Question_Title"]
            intro = row["Intro_Text"]
            question = row["Question_text"]

            print(f"[{i}] Processing → {title}")
            concepts = run_magistral_two_step(intro, question)
            results[title] = concepts

    with open(output_path, "w", encoding="utf-8") as out:
        json.dump(results, out, indent=4, ensure_ascii=False)

    print(f"\n✔ Saved results to {output_path.resolve()}")


# ---------------------------
# Main
# ---------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    process_csv(args.input, args.output)