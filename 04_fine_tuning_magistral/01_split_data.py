import argparse
import csv
import os
import re
from typing import List, Tuple


QUESTION_NUM_RE = re.compile(r"^\s*(\d+)\s*\.")


def parse_question_number(title: str) -> int:
    match = QUESTION_NUM_RE.match(title or "")
    if not match:
        return -1
    try:
        return int(match.group(1))
    except ValueError:
        return -1


def split_by_chapter(raw_lines: List[str], title_idx: int) -> Tuple[List[str], List[str]]:
    train: List[str] = []
    test: List[str] = []

    chapter: List[str] = []
    for line in raw_lines:
        row = next(csv.reader([line]))
        title = row[title_idx] if title_idx < len(row) else ""
        qnum = parse_question_number(title)
        if qnum == 1 and chapter:
            test.extend(chapter[-2:] if len(chapter) >= 2 else chapter)
            train.extend(chapter[:-2] if len(chapter) > 2 else [])
            chapter = []
        chapter.append(line)

    if chapter:
        test.extend(chapter[-2:] if len(chapter) >= 2 else chapter)
        train.extend(chapter[:-2] if len(chapter) > 2 else [])

    return train, test


def write_raw(path: str, header_line: str, lines: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(header_line)
        if not header_line.endswith("\n"):
            f.write("\n")
        for line in lines:
            f.write(line)
            if not line.endswith("\n"):
                f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", default="glannon_dataset.csv")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--train-name", default="glannon_train.csv")
    parser.add_argument("--test-name", default="glannon_test.csv")
    args = parser.parse_args()

    with open(args.csv_path, "r", encoding="utf-8", newline="") as f:
        lines = f.read().splitlines()

    if not lines:
        raise ValueError("CSV header is empty; cannot find Question_Title column.")
    header_line = lines[0]
    header = next(csv.reader([header_line]), [])
    try:
        title_idx = header.index("Question_Title")
    except ValueError as exc:
        raise ValueError("CSV header missing required column: Question_Title") from exc

    train_lines, test_lines = split_by_chapter(lines[1:], title_idx)

    train_path = os.path.join(args.out_dir, args.train_name)
    test_path = os.path.join(args.out_dir, args.test_name)
    write_raw(train_path, header_line, train_lines)
    write_raw(test_path, header_line, test_lines)

    print(f"Train: {len(train_lines)} rows -> {train_path}")
    print(f"Test:  {len(test_lines)} rows -> {test_path}")


if __name__ == "__main__":
    main()
