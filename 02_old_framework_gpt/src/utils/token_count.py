import csv
import json
import ast
from typing import Iterable, List, Callable

def get_tokenizer(prefer_tiktoken: bool = True) -> Callable[[str], int]:
    """
    Return a tokenizer function that given a string returns token count.
    Prefers tiktoken (cl100k_base ~ GPT-3.5) if available, otherwise falls back to
    the GPT-2 byte-pair tokenizer from the 'transformers' fast tokenizers.
    """
    if prefer_tiktoken:
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            return lambda s: len(enc.encode(s or ""))
        except Exception:
            pass

    # fallback: transformers' GPT2 tokenizer (fast) - CPU only, reasonably close approximation
    try:
        from transformers import GPT2TokenizerFast
        model_ref = "gpt2"
        tok = GPT2TokenizerFast.from_pretrained(model_ref)
        print(f"Using model path: {model_ref}")
        print("Using adapters path: None")
        return lambda s: len(tok.encode(s or ""))
    except Exception:
        # last resort: simple whitespace tokenizer (poor approximation)
        return lambda s: len((s or "").split())

def _parse_possible_answers(field: str) -> List[str]:
    """
    Parse a CSV cell that should contain a list of possible answers.
    Tries JSON, then Python literal, then splits on '||' or comma as fallback.
    """
    if field is None:
        return []
    field = field.strip()
    if not field:
        return []
    # try JSON
    try:
        parsed = json.loads(field)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    # try python literal
    try:
        parsed = ast.literal_eval(field)
        if isinstance(parsed, (list, tuple, set)):
            return [str(x) for x in parsed]
    except Exception:
        pass
    # fallback heuristics
    if "||" in field:
        return [p.strip() for p in field.split("||") if p.strip()]
    # try comma separated but be mindful of single answers containing commas
    parts = [p.strip() for p in field.split(",") if p.strip()]
    return parts

def count_tokens_in_csv(csv_path: str,
                        question_col: str = "Question",
                        possible_answers_col: str = "Possible Answers",
                        tokenizer_fn: Callable[[str], int] | None = None) -> dict:
    """
    Count total tokens in the Question column and total tokens across all possible answers.
    Returns a dict with totals and per-row breakdown optional list.
    """
    if tokenizer_fn is None:
        tokenizer_fn = get_tokenizer()

    total_question_tokens = 0
    total_possible_answers_tokens = 0
    rows_processed = 0
    per_row = []  # optional detailed info

    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows_processed += 1
            q_text = row.get(question_col) or ""
            q_tokens = tokenizer_fn(q_text)
            total_question_tokens += q_tokens

            pa_field = row.get(possible_answers_col, "")
            answers = _parse_possible_answers(pa_field)
            # count tokens across all answers for this row (sum of token counts of each answer)
            ans_tokens = sum(tokenizer_fn(a) for a in answers)
            total_possible_answers_tokens += ans_tokens

            per_row.append({
                "row": rows_processed,
                "question_tokens": q_tokens,
                "num_answers": len(answers),
                "answers_tokens": ans_tokens
            })

    return {
        "rows": rows_processed,
        "total_question_tokens": total_question_tokens,
        "total_possible_answers_tokens": total_possible_answers_tokens,
        "per_row": per_row
    }

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python token_count.py path/to/file.csv")
        sys.exit(1)
    path = sys.argv[1]
    # install note: prefer tiktoken for close GPT-3.5 counting:
    # pip install tiktoken
    res = count_tokens_in_csv(path)
    print(f"Rows processed: {res['rows']}")
    print(f"Total Question tokens: {res['total_question_tokens']}")
    print(f"Total Possible Answers tokens: {res['total_possible_answers_tokens']}")
    # optional: print small sample
    sample = res["per_row"][:5]
    if sample:
        print("Sample per-row (first 5):")
        for r in sample:
            print(f" row {r['row']}: question_tokens={r['question_tokens']}, "
                  f"num_answers={r['num_answers']}, answers_tokens={r['answers_tokens']}")
