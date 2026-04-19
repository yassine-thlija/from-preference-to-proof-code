import argparse
import ast
import csv
import json
import os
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
from peft import LoraConfig, get_peft_model, TaskType


SYSTEM_PROMPT_WITH_INTRO = (
    "You are a legal expert. "
    "You will be given introductory text that may help answer the question. "
    "Given a multiple-choice question, respond with ONLY the single letter "
    "(A, B, C, D, E,...) of the correct answer. No explanation."
)

SYSTEM_PROMPT_NO_INTRO = (
    "You are a legal expert. "
    "Given a multiple-choice question, respond with ONLY the single letter "
    "(A, B, C, D, E,...) of the correct answer. No explanation."
)

USER_PROMPT_WITH_INTRO = (
    "Introductory text:\n{intro}\n\n"
    "Question:\n{question}\n\n"
    "Possible answers:\n{answers}\n\n"
    "Reply with only the letter of the correct answer."
)

USER_PROMPT_NO_INTRO = (
    "Question:\n{question}\n\n"
    "Possible answers:\n{answers}\n\n"
    "Reply with only the letter of the correct answer."
)


@dataclass
class QAItem:
    intro_text: str
    question_title: str
    question_text: str
    possible_answers: str
    analysis: str
    correct_answer: str


class QADataset(Dataset):
    def __init__(self, rows: List[QAItem], tokenizer, max_length: int, with_intro: bool):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.with_intro = with_intro

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        row = self.rows[idx]
        if self.with_intro:
            user_prompt = USER_PROMPT_WITH_INTRO.format(
                intro=row.intro_text,
                question=row.question_text,
                answers=row.possible_answers,
            )
            system_prompt = SYSTEM_PROMPT_WITH_INTRO
        else:
            user_prompt = USER_PROMPT_NO_INTRO.format(
                question=row.question_text,
                answers=row.possible_answers,
            )
            system_prompt = SYSTEM_PROMPT_NO_INTRO
        messages_prompt = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        messages_full = messages_prompt + [
            {"role": "assistant", "content": row.correct_answer},
        ]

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


def load_csv(csv_path: str) -> List[QAItem]:
    rows: List[QAItem] = []
    skipped = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            correct = normalize_correct_answer(str(r["Correct_answer"]).strip())
            if not correct:
                skipped += 1
                continue
            rows.append(
                QAItem(
                    intro_text=r["Intro_Text"],
                    question_title=r["Question_Title"],
                    question_text=r["Question_text"],
                    possible_answers=normalize_answers(r["Possible_Answers"]),
                    analysis=r["Analysis"],
                    correct_answer=correct,
                )
            )
    if skipped:
        print(f"[WARN] Skipped {skipped} rows with empty/invalid Correct_answer.")
    return rows


def normalize_answers(raw: str) -> str:
    raw = raw.strip()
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
    for ch in raw.strip().upper():
        if ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            return ch
    return ""


def build_messages(intro: str, question: str, answers: str, with_intro: bool) -> List[Dict[str, str]]:
    if with_intro:
        user_prompt = USER_PROMPT_WITH_INTRO.format(
            intro=intro,
            question=question,
            answers=answers,
        )
        system_prompt = SYSTEM_PROMPT_WITH_INTRO
    else:
        user_prompt = USER_PROMPT_NO_INTRO.format(
            question=question,
            answers=answers,
        )
        system_prompt = SYSTEM_PROMPT_NO_INTRO
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]




def extract_letter(text: str) -> str:
    for ch in text.strip():
        if ch in "ABCDE":
            return ch
    for ch in text.strip().upper():
        if ch in "ABCDE":
            return ch
    return ""


def evaluate_model(model, tokenizer, rows: List[QAItem], max_new_tokens: int, with_intro: bool) -> Dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    tp = 0
    fp = 0
    fn = 0
    tn = 0
    outputs = []

    for r in rows:
        messages = build_messages(r.intro_text, r.question_text, r.possible_answers, with_intro)
        tokenized = tokenizer.apply_chat_template(
            messages,
            return_dict=True,
        )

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
            tp += 1
        else:
            fn += 1
        total += 1

    acc = correct / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total": total,
        "correct": correct,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "outputs": outputs,
    }


def save_eval(outputs: Dict[str, float], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "accuracy": outputs["accuracy"],
        "precision": outputs["precision"],
        "recall": outputs["recall"],
        "f1": outputs["f1"],
        "total": outputs["total"],
        "correct": outputs["correct"],
        "tp": outputs["tp"],
        "fp": outputs["fp"],
        "fn": outputs["fn"],
        "tn": outputs["tn"],
        "predictions": outputs["outputs"],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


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


def print_metrics_table(label: str, outputs: Dict[str, float]) -> None:
    cols = ["accuracy", "precision", "recall", "f1"]
    header = " | ".join([label] + [c.upper() for c in cols])
    values = " | ".join(
        [""]
        + [f"{outputs[c]:.4f}" for c in cols]
    )
    print(header)
    print("-" * len(header))
    print(values)


class TrainAccuracyCallback(TrainerCallback):
    def __init__(self, tokenizer, rows: List[QAItem], max_new_tokens: int, with_intro: bool):
        self.tokenizer = tokenizer
        self.rows = rows
        self.max_new_tokens = max_new_tokens
        self.with_intro = with_intro

    def on_epoch_end(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None:
            return
        was_training = model.training
        outputs = evaluate_model(model, self.tokenizer, self.rows, self.max_new_tokens, self.with_intro)
        if was_training:
            model.train()
        epoch_label = f"{state.epoch:.0f}" if state.epoch is not None else "?"
        print(f"Train accuracy after epoch {epoch_label}: {outputs['accuracy']:.4f} ({outputs['correct']}/{outputs['total']})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", default="glannon_train.csv")
    parser.add_argument("--test-csv", default="glannon_test.csv")
    parser.add_argument("--out-dir", default="magistral_fine_tuned")
    parser.add_argument("--model-id", default="mistralai/Magistral-Small-2509")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--with-intro", action="store_true", default=False)

    parser.add_argument("--do-pre-eval", action="store_true")
    parser.add_argument("--do-train", action="store_true")
    parser.add_argument("--do-post-eval", action="store_true")

    parser.add_argument("--output-model-dir", default="fine_tuned")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")

    args = parser.parse_args()

    train_rows = load_csv(args.train_csv)
    test_rows = load_csv(args.test_csv)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        tokenizer_type="mistral",
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print(f"Using model path: {args.model_id}")
    print("Using adapters path: None")

    model = Mistral3ForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # Pre-train inference disabled by request.
    if args.do_pre_eval:
        pre_eval = evaluate_model(model, tokenizer, test_rows, args.max_new_tokens, args.with_intro)
        save_eval(pre_eval, os.path.join(args.out_dir, "eval_pre.json"))
        save_pretrain_outputs_txt(pre_eval, "pre_train_outputs.txt")
        print_metrics_table("PRE", pre_eval)
        print(f"Pre-train accuracy: {pre_eval['accuracy']:.4f} ({pre_eval['correct']}/{pre_eval['total']})")

    if args.do_train:
        train_ds = QADataset(train_rows, tokenizer, args.max_length, args.with_intro)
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
            callbacks=[TrainAccuracyCallback(tokenizer, train_rows, args.max_new_tokens, args.with_intro)],
        )

        trainer.train()
        trainer.save_model(args.output_model_dir)
        tokenizer.save_pretrained(args.output_model_dir)

    if args.do_post_eval:
        eval_model = Mistral3ForConditionalGeneration.from_pretrained(
            args.output_model_dir,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        print(f"Using model path: {args.output_model_dir}")
        print("Using adapters path: None")
        post_eval = evaluate_model(eval_model, tokenizer, test_rows, args.max_new_tokens, args.with_intro)
        save_eval(post_eval, os.path.join(args.out_dir, "eval_post.json"))
        print(f"Post-train accuracy: {post_eval['accuracy']:.4f} ({post_eval['correct']}/{post_eval['total']})")


if __name__ == "__main__":
    main()
