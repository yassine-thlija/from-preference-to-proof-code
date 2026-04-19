import argparse
import ast
import csv
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    Mistral3ForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from peft import LoraConfig, PeftModel, TaskType, get_peft_model

THINK_OPEN = "[THINK]"
THINK_CLOSE = "[/THINK]"

# =========================
# PROMPTS (THINK + INTRO ONLY)
# =========================

SYSTEM_PROMPT_THINK_WITH_INTRO = (
    "You are a legal expert. "
    "You will be given introductory text that may help answer the question. "
    "A user will ask you to solve a task. You should first draft your thinking process "
    "(inner monologue) until you have derived the final answer. Afterwards, output ONLY "
    "the single letter (A, B, C, D, E,...) of the correct answer on the last line. "
    "No explanation outside [THINK]...[/THINK]."
    "\n\n"
    "Keep your thinking concise (no more than 600 tokens). "
    "Your thinking process must follow the template:\n"
    "[THINK]\n"
    "Your analysis of the legal problem, like using the Introductory text and the Question to reason about which answer is the correct one and why all the other answers are wrong\n"
    "[/THINK]\n"
)

USER_PROMPT_THINK_WITH_INTRO = (
    "Introductory text:\n{intro}\n\n"
    "Question:\n{question}\n\n"
    "Possible answers:\n{answers}\n\n"
    "Keep your thinking concise (no more than 600 tokens). "
    "Your thinking process must follow the template below: "
    "[THINK] Your analysis of the legal problem, like using the Introductory text and the Question to reason about which answer is the correct one and why all the other answers are wrong[/THINK], "
    "then output the final letter only."
)


# =========================
# DATA
# =========================

@dataclass
class QAItem:
    intro_text: str
    question_title: str
    question_text: str
    possible_answers: str
    analysis: str
    correct_answer: str


def safe_str(x) -> str:
    return "" if x is None else str(x)


def normalize_answers(raw: str) -> str:
    raw = safe_str(raw).strip()
    if not raw:
        return ""
    if raw.startswith("["):
        try:
            items = ast.literal_eval(raw)
            if isinstance(items, list):
                return "\n".join(str(x).strip() for x in items)
        except Exception:
            pass
    return raw


def normalize_correct_answer(raw: str) -> str:
    raw = safe_str(raw).strip().upper()
    for ch in raw:
        if "A" <= ch <= "Z":
            return ch
    return ""


def normalize_analysis(raw: str) -> str:
    txt = safe_str(raw).strip()
    return txt


def load_csv(csv_path: str) -> List[QAItem]:
    rows: List[QAItem] = []
    skipped = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            correct = normalize_correct_answer(r.get("Correct_answer", ""))
            if not correct:
                skipped += 1
                continue

            rows.append(
                QAItem(
                    intro_text=safe_str(r.get("Intro_Text", "")),
                    question_title=safe_str(r.get("Question_Title", "")),
                    question_text=safe_str(r.get("Question_text", "")),
                    possible_answers=normalize_answers(r.get("Possible_Answers", "")),
                    analysis=safe_str(r.get("Analysis", "")),
                    correct_answer=correct,
                )
            )

    if skipped:
        print(f"[WARN] Skipped {skipped} rows with empty/invalid Correct_answer.")
    return rows


def build_messages(row: QAItem) -> List[Dict[str, str]]:
    user_prompt = USER_PROMPT_THINK_WITH_INTRO.format(
        intro=safe_str(row.intro_text).strip(),
        question=safe_str(row.question_text).strip(),
        answers=safe_str(row.possible_answers).strip(),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_THINK_WITH_INTRO},
        {"role": "user", "content": user_prompt},
    ]


def build_assistant_target(row: QAItem) -> str:
    """
    [THINK] analysis [/THINK]
    ANSWER
    """
    ans = normalize_correct_answer(row.correct_answer)
    if not ans:
        return ""

    reasoning = normalize_analysis(row.analysis)
    return f"{THINK_OPEN}\n{reasoning}\n{THINK_CLOSE}\n{ans}"


# =========================
# DATASET
# =========================

class QADataset(Dataset):
    def __init__(
        self,
        rows: List[QAItem],
        tokenizer,
        max_length: int,
    ):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        row = self.rows[idx]

        messages_prompt = build_messages(row)
        assistant_target = build_assistant_target(row)

        if not assistant_target.strip():
            raise ValueError(f"Empty assistant target at idx={idx}")

        messages_full = messages_prompt + [{"role": "assistant", "content": assistant_target}]

        prompt_tok = self.tokenizer.apply_chat_template(
            messages_prompt,
            return_dict=True,
            truncation=True,
            max_length=self.max_length,
        )
        full_tok = self.tokenizer.apply_chat_template(
            messages_full,
            return_dict=True,
            continue_final_message=True,
            truncation=True,
            max_length=self.max_length,
        )

        input_ids = full_tok["input_ids"]
        attention_mask = full_tok["attention_mask"]

        prompt_len = len(prompt_tok["input_ids"])
        labels = [-100] * prompt_len + input_ids[prompt_len:]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class QACollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)

        input_ids = []
        attention_mask = []
        labels = []

        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.tokenizer.pad_token_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            labels.append(item["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


# =========================
# EVAL
# =========================

def extract_letter(text: str) -> str:
    text = safe_str(text).strip()

    # Prefer content after the last closing think tag (supports old and new tags).
    if THINK_CLOSE in text:
        text = text.rsplit(THINK_CLOSE, 1)[-1]
    elif "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]

    # Prefer the last non-empty line (common format: answer on final line).
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tail = lines[-1] if lines else text.strip()

    # Strong patterns first.
    m = re.search(r"(?:final\s*answer|answer)\s*[:\-]?\s*([A-J])\b", tail, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"(?:^|[\s\(\[\{])([A-J])(?:[\s\)\]\}\.\,]|$)", tail, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # Fallback: scan all lines for the last standalone answer-looking letter.
    matches = re.findall(r"(?:final\s*answer|answer)\s*[:\-]?\s*([A-J])\b", text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    matches = re.findall(r"(?:^|[\s\(\[\{])([A-J])(?:[\s\)\]\}\.\,]|$)", text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    return ""


class TrainAccuracyCallback(TrainerCallback):
    def __init__(self, tokenizer, rows: List[QAItem], max_new_tokens: int):
        self.tokenizer = tokenizer
        self.rows = rows
        self.max_new_tokens = max_new_tokens

    def on_epoch_end(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None:
            return
        was_training = model.training
        outputs = evaluate_model(model, self.tokenizer, self.rows, self.max_new_tokens)
        if was_training:
            model.train()
        epoch_label = f"{state.epoch:.0f}" if state.epoch is not None else "?"
        print(f"Train accuracy after epoch {epoch_label}: {outputs['accuracy']:.4f} ({outputs['correct']}/{outputs['total']})")


def evaluate_model(model, tokenizer, rows: List[QAItem], max_new_tokens: int) -> Dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    outputs = []

    for r in rows:
        messages = build_messages(r)
        tokenized = tokenizer.apply_chat_template(messages, return_dict=True)

        input_ids = torch.tensor(tokenized["input_ids"], device=model.device).unsqueeze(0)
        attention_mask = torch.tensor(tokenized["attention_mask"], device=model.device).unsqueeze(0)

        with torch.inference_mode():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.0,
                top_p=None,
                top_k=None,
            )

        gen = out[0][input_ids.shape[-1]:]
        text = tokenizer.decode(gen, skip_special_tokens=True).strip()
        pred = extract_letter(text)

        outputs.append({
            "question_title": r.question_title,
            "gold": r.correct_answer,
            "pred": pred,
            "raw": text,
        })

        if pred == r.correct_answer:
            correct += 1
        total += 1

    acc = correct / total if total else 0.0
    return {
        "accuracy": acc,
        "total": total,
        "correct": correct,
        "outputs": outputs,
    }


def save_eval(outputs: Dict[str, float], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2, ensure_ascii=False)


def save_pretrain_outputs_txt(outputs: Dict[str, float], out_path: str) -> None:
    lines = []
    for item in outputs["outputs"]:
        lines.append(f"Title: {item['question_title']}")
        lines.append(f"Gold: {item['gold']}")
        lines.append(f"Pred: {item['pred']}")
        lines.append(f"Raw: {item['raw']}")
        lines.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def ensure_think_tokens(tokenizer) -> int:
    vocab = tokenizer.get_vocab()
    additional = [tok for tok in (THINK_OPEN, THINK_CLOSE) if tok not in vocab]
    if not additional:
        return 0
    return tokenizer.add_special_tokens({"additional_special_tokens": additional})


# =========================
# MAIN
# =========================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", default="glannon_train.csv")
    parser.add_argument("--test-csv", default="glannon_test.csv")
    parser.add_argument("--out-dir", default="magistral_fine_tuned_think")
    parser.add_argument("--model-id", default="mistralai/Magistral-Small-2509")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=1024)

    parser.add_argument("--do-pre-eval", action="store_true")
    parser.add_argument("--do-train", action="store_true")
    parser.add_argument("--do-post-eval", action="store_true")

    parser.add_argument("--output-model-dir", default="magistral_fine_tuned_think")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--logging-steps", type=int, default=20)

    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", default="q_proj,gate_proj,v_proj,o_proj,up_proj,down_proj")

    args = parser.parse_args()

    train_rows_primary = load_csv(args.train_csv)
    train_rows_extra = load_csv(args.test_csv)
    train_rows = train_rows_primary + train_rows_extra
    print(
        f"Loaded training rows: {len(train_rows_primary)} from {args.train_csv} + "
        f"{len(train_rows_extra)} from {args.test_csv} = {len(train_rows)} total"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        tokenizer_type="mistral",
    )
    added_tokens = ensure_think_tokens(tokenizer)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print(f"Using model path: {args.model_id}")
    print("Using adapters path: None")

    model = Mistral3ForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if added_tokens:
        model.resize_token_embeddings(len(tokenizer))

    if args.do_pre_eval:
        pre_eval = evaluate_model(model, tokenizer, train_rows, args.max_new_tokens)
        save_eval(pre_eval, os.path.join(args.out_dir, "eval_pre.json"))
        save_pretrain_outputs_txt(pre_eval, "pre_train_outputs.txt")
        print(f"Pre-train accuracy (combined training data): {pre_eval['accuracy']:.4f} ({pre_eval['correct']}/{pre_eval['total']})")

    if args.do_train:
        train_ds = QADataset(
            train_rows,
            tokenizer,
            args.max_length,
        )
        data_collator = QACollator(tokenizer)

        model.config.use_cache = False
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=[m.strip() for m in args.lora_target_modules.split(",") if m.strip()],
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        training_args = TrainingArguments(
            output_dir=args.output_model_dir,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            save_total_limit=2,
            bf16=True,
            fp16=False,
            report_to=[],
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            data_collator=data_collator,
            callbacks=[
                TrainAccuracyCallback(tokenizer, train_rows, args.max_new_tokens)
            ],
        )

        trainer.train()
        trainer.save_model(args.output_model_dir)
        tokenizer.save_pretrained(args.output_model_dir)

    if args.do_post_eval:
        base_eval_model = Mistral3ForConditionalGeneration.from_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        eval_model = PeftModel.from_pretrained(base_eval_model, args.output_model_dir)
        print(f"Using model path: {args.model_id}")
        print(f"Using adapters path: {args.output_model_dir}")
        post_eval = evaluate_model(eval_model, tokenizer, train_rows, args.max_new_tokens)
        save_eval(post_eval, os.path.join(args.out_dir, "eval_post.json"))
        print(f"Post-train accuracy (combined training data): {post_eval['accuracy']:.4f} ({post_eval['correct']}/{post_eval['total']})")


if __name__ == "__main__":
    main()
