import re
import csv
import pdfplumber
from dataclasses import dataclass
from typing import List, Dict, Tuple


# =========================
# CONFIG: Chapters of interest
# =========================
CHAPTERS_OF_INTEREST = [
    "Diversity Jurisdiction: The Basic Rules",
    "Federal Claims and Federal Cases",
    "Jurisdiction: The Defendant Chooses the Forum",
    "Personal Jurisdiction: Myth and Minimum Contact",
    "More Personal Jurisdiction: General In Personam Jurisdiction and In Rem Jurisdiction",
    "More than an Afterthought: Long- arm Statutes as a Limit on Personal Jurisdiction",
    "Home and Away: Litigating Objections to the Court’s Jurisdiction",
    "Due Process and Common Sense: Notice and Service of Process",
    "Venue and Transfer: More Limits on the Place of Suit",
    "State Law in Federal Courts: Basics of the Erie Doctrine",
    "Venue and Transfer: More Limits on the Place of Suit",
    "Two Ways to Run a Railroad: Substance and Procedure After York, Byrd, and Hanna",
    "The Scope of the Action: Joinder of Claims and Parties Under the Federal Rules",
    "Of Hooks and Nuclei: Supplemental Jurisdiction over State Law Claims",
    "Sufficient Allegations: Pleading Under the Federal Rules",
    "Change over Time: Amending the Pleadings Under Rule",
    "Never Forget Rule 11: Representations to the Court",
    "Technicalities, Technicalities: Pre-answer Motions Under the Federal Rules",
    "Probing to the Limits: The Scope of Discovery Under the Federal Rules",
    "The Basic Tools of Discovery in Federal Court",
    "Dispositive Motions: Dismissal for Failure to State a Claim and Summary Judgment",
    "Judgment as a Matter of Law in the Federal Courts",
    "Second Time Around: The Grounds and Procedure for Motions for New Trial",
    "The Quest for Finality: Claim Preclusion Under the Second Restatement of Judgments",
    "Collateral Estoppel, Issue Preclusion, Whatever",
]


# =========================
# CSV Row model
# =========================
@dataclass
class RowItem:
    intro_text: str
    question_title: str
    question_text: str
    possible_answers: List[str]
    analysis: str
    correct_answer: str


# =========================
# Markers / regex
# =========================
CH_OVERVIEW = "CHAPTER OVERVIEW"
PICKS_MARK = "Glannon’s Picks"   # curly apostrophe

QUESTION_START_RE = re.compile(r"\bQUESTION\s+(\d+)\.\s*")
ANALYSIS_START_RE = re.compile(r"\bANALYSIS\.\s*")


# =========================
# Text utilities
# =========================
def one_line(text: str) -> str:
    return " ".join(text.split()).strip()


def normalize_text_keep_lines(s: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.splitlines()]
    return " ".join([ln for ln in lines if ln])


def extract_pdf_to_text(pdf_path: str) -> str:
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return " ".join(pages)


# =========================
# Chapter spans (last occurrence)
# =========================
def dedupe_preserve_order(seq: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def build_chapter_spans(raw_text: str, chapters: List[str]) -> List[Tuple[str, int, int]]:
    chapters = dedupe_preserve_order(chapters)

    found: List[Tuple[str, int]] = []
    for ch in chapters:
        pos = raw_text.rfind(ch)
        if pos == -1:
            print(f"[WARN] Chapter not found (skipping): {ch}")
            continue
        found.append((ch, pos))

    found.sort(key=lambda x: x[1])

    spans: List[Tuple[str, int, int]] = []
    for i, (ch, start) in enumerate(found):
        end = found[i + 1][1] if i + 1 < len(found) else len(raw_text)
        spans.append((ch, start, end))

    return spans


# =========================
# Overview -> Subchapters
# =========================
def extract_overview_block(full_chapter_text: str) -> str:
    ov = full_chapter_text.find(CH_OVERVIEW)
    if ov == -1:
        return ""

    after_ov = ov + len(CH_OVERVIEW)
    picks = full_chapter_text.find(PICKS_MARK, after_ov)
    if picks == -1:
        return ""

    return full_chapter_text[after_ov:picks].strip()


def extract_subchapters_from_overview(overview_block: str) -> List[str]:
    if not overview_block:
        return []

    pat = re.compile(r"\b([A-Z])\.\s+")
    matches = list(pat.finditer(overview_block))
    if not matches:
        return []

    subchapters: List[str] = []
    expected = "A"

    for i, m in enumerate(matches):
        letter = m.group(1)
        if letter != expected:
            break

        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(overview_block)

        chunk = overview_block[start:end].strip()
        chunk = one_line(chunk)
        subchapters.append(chunk)

        expected = chr(ord(expected) + 1)

    return subchapters


# =========================
# Picks parsing (Correct answers)
# =========================
def parse_picks_for_chapter(full_chapter_text: str) -> Dict[int, str]:
    p = full_chapter_text.rfind(PICKS_MARK)
    if p == -1:
        return {}

    picks_block = one_line(full_chapter_text[p:])

    entry_starts = list(re.finditer(r"\b(\d+)\.\s+", picks_block))
    if not entry_starts:
        return {}

    # Keep only the initial, strictly increasing sequence of picks entries.
    # This prevents later "1." occurrences in the narrative from being treated as picks.
    filtered_starts = []
    last_qnum = -1
    for m in entry_starts:
        qnum = int(m.group(1))
        if qnum <= last_qnum:
            break
        filtered_starts.append(m)
        last_qnum = qnum

    entry_starts = filtered_starts
    if not entry_starts:
        return {}

    out: Dict[int, str] = {}

    for i, m in enumerate(entry_starts):
        qnum = int(m.group(1))
        start = m.end()
        end = entry_starts[i + 1].start() if i + 1 < len(entry_starts) else len(picks_block)
        entry_text = picks_block[start:end].strip()

        trailing = re.search(r"([A-G])\s*$", entry_text)
        if trailing:
            out[qnum] = trailing.group(1)
            continue

        letters = re.findall(r"\b([A-G])\b", entry_text)
        if letters:
            out[qnum] = letters[-1]

    return out


# =========================
# Subchapter slicing
# =========================
def build_subchapter_spans(chapter_narrative: str, subchapters: List[str]) -> List[Tuple[str, int, int]]:
    positions: List[Tuple[str, int]] = []
    for s in subchapters:
        pos = chapter_narrative.find(s)
        if pos == -1:
            prefix = s[:25]
            pos = chapter_narrative.find(prefix)
        if pos == -1:
            print(f"[WARN] Subchapter not found (skipping): {s}")
            continue
        positions.append((s, pos))

    positions.sort(key=lambda x: x[1])

    spans: List[Tuple[str, int, int]] = []
    for i, (title, start) in enumerate(positions):
        end = positions[i + 1][1] if i + 1 < len(positions) else len(chapter_narrative)
        spans.append((title, start, end))
    return spans


# =========================
# NEW: Title parsing rule v5
# =========================
def split_title_and_body(q_part: str, max_dot_len: int = 20) -> Tuple[str, str]:
    """
    New rule:
    - Prefer '.' as title terminator.
    - If the '.' would make title length > max_dot_len, then use first '?' or '!' instead.
    - Protect abbreviation 'St.' so it doesn't terminate the title.
    """
    q_part = q_part.strip()
    if not q_part:
        return "", ""

    protected_abbrs = {"St."}

    # Find first VALID dot (not in protected abbreviation)
    dot_pos = -1
    i = 0
    while True:
        d = q_part.find(".", i)
        if d == -1:
            break

        window_start = max(0, d - 5)
        window = q_part[window_start:d + 1].strip()
        if any(window.endswith(abbr) for abbr in protected_abbrs):
            i = d + 1
            continue

        dot_pos = d
        break

    # Compute first ? and !
    q_pos = q_part.find("?")
    e_pos = q_part.find("!")

    # pick earliest of ?/! if present
    punct_pos = -1
    punct_char = ""
    candidates = [(q_pos, "?"), (e_pos, "!")]
    candidates = [(pos, ch) for pos, ch in candidates if pos != -1]
    if candidates:
        punct_pos, punct_char = min(candidates, key=lambda x: x[0])

    # Apply your rule:
    # - Use '.' if found AND title length <= max_dot_len
    # - Otherwise use first ? or ! if present
    if dot_pos != -1:
        tentative_title = q_part[:dot_pos].strip()
        if len(tentative_title) <= max_dot_len:
            title = tentative_title
            body = q_part[dot_pos + 1:].strip()
            return title, body

    # If dot is missing OR dot-title too long -> use ? or ! if present
    if punct_pos != -1:
        title = q_part[:punct_pos].strip()
        body = q_part[punct_pos + 1:].strip()
        return title, body

    # Fallback: if neither works, fall back to dot (even if long) or entire string
    if dot_pos != -1:
        title = q_part[:dot_pos].strip()
        body = q_part[dot_pos + 1:].strip()
        return title, body

    return q_part.strip(), ""


# =========================
# Question parsing inside subchapter
# =========================
def extract_answers_from_question_text(q_text_plus_choices: str) -> Tuple[str, List[str]]:
    a = re.search(r"\bA\.\s+", q_text_plus_choices)
    if not a:
        return one_line(q_text_plus_choices), []

    q_text = q_text_plus_choices[:a.start()].strip()
    choices = q_text_plus_choices[a.start():].strip()

    parts = re.split(r"\b([A-Z])\.\s+", choices)

    answers: List[str] = []
    expected = "A"
    for i in range(1, len(parts), 2):
        letter = parts[i]
        if letter != expected:
            break
        ans = parts[i + 1].strip()
        answers.append(f"{letter}. {one_line(ans)}")
        expected = chr(ord(expected) + 1)

    return one_line(q_text), answers


def parse_subchapter_text(full_sub_text: str, picks_map: Dict[int, str], detected_titles: List[str]) -> List[RowItem]:
    out: List[RowItem] = []

    first_q = QUESTION_START_RE.search(full_sub_text)
    if not first_q:
        return out

    intro_text = one_line(full_sub_text[:first_q.start()].strip())

    q_matches = list(QUESTION_START_RE.finditer(full_sub_text))
    for i, qm in enumerate(q_matches):
        qnum = int(qm.group(1))
        q_start = qm.end()
        q_end = q_matches[i + 1].start() if i + 1 < len(q_matches) else len(full_sub_text)
        q_block = full_sub_text[q_start:q_end].strip()

        am = ANALYSIS_START_RE.search(q_block)
        if not am:
            continue

        q_part = q_block[:am.start()].strip()
        analysis_part = q_block[am.end():].strip()

        q_title_raw, q_body = split_title_and_body(q_part, max_dot_len=30)

        q_title = f"{qnum}. {one_line(q_title_raw)}"
        detected_titles.append(q_title)

        question_text, answers = extract_answers_from_question_text(q_body)
        analysis_text = one_line(analysis_part)
        correct = picks_map.get(qnum, "")

        out.append(
            RowItem(
                intro_text=intro_text,
                question_title=q_title,
                question_text=question_text,
                possible_answers=answers,
                analysis=analysis_text,
                correct_answer=correct,
            )
        )

    return out


# =========================
# CSV writing
# =========================
def write_csv(rows: List[RowItem], out_csv: str) -> None:
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Intro_Text",
            "Question_Title",
            "Question_text",
            "Possible_Answers",
            "Analysis",
            "Correct_answer",
        ])

        for r in rows:
            w.writerow([
                one_line(r.intro_text),
                one_line(r.question_title),
                one_line(r.question_text),
                str(r.possible_answers),
                one_line(r.analysis),
                r.correct_answer,
            ])


# =========================
# Main
# =========================
def main():
    pdf_path = "path/to/book.pdf"
    out_txt = "glannon_full.txt"
    out_csv = "glannon_dataset.csv"

    print(f"[INFO] Reading PDF: {pdf_path}")
    raw = extract_pdf_to_text(pdf_path)
    raw = normalize_text_keep_lines(raw)

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(raw)

    print(f"[INFO] Saved extracted text: {out_txt}")
    print(f"[INFO] Raw length chars: {len(raw)}")

    chapter_spans = build_chapter_spans(raw, CHAPTERS_OF_INTEREST)
    print(f"[INFO] Chapters found/spanned: {len(chapter_spans)}")

    all_rows: List[RowItem] = []
    detected_question_titles: List[str] = []

    for ch_title, ch_start, ch_end in chapter_spans:
        full_chapter_text = raw[ch_start:ch_end]
        print(f"\n[INFO] Chapter span: {ch_title}")
        print(f"       start={ch_start}, end={ch_end}, len={ch_end - ch_start}")

        overview_block = extract_overview_block(full_chapter_text)
        subchapters = extract_subchapters_from_overview(overview_block)
        picks_map = parse_picks_for_chapter(full_chapter_text)

        print(f"       subchapters from overview: {len(subchapters)}")
        print(f"       picks parsed (LAST picks): {len(picks_map)}")

        if not subchapters:
            continue

        ov_pos = full_chapter_text.find(CH_OVERVIEW)
        first_picks_after_overview = full_chapter_text.find(PICKS_MARK, ov_pos if ov_pos != -1 else 0)
        last_picks = full_chapter_text.rfind(PICKS_MARK)

        if first_picks_after_overview == -1 or last_picks == -1 or last_picks <= first_picks_after_overview:
            continue

        chapter_narrative = full_chapter_text[first_picks_after_overview + len(PICKS_MARK): last_picks]
        chapter_narrative = normalize_text_keep_lines(chapter_narrative)

        sub_spans = build_subchapter_spans(chapter_narrative, subchapters)
        print(f"       subchapter spans built: {len(sub_spans)}")

        for sub_title, s_start, s_end in sub_spans:
            full_sub_text = chapter_narrative[s_start:s_end]
            rows = parse_subchapter_text(full_sub_text, picks_map, detected_question_titles)
            all_rows.extend(rows)

    print("\n========== DETECTED QUESTION TITLES ==========")
    for t in detected_question_titles:
        print(t)

    write_csv(all_rows, out_csv)
    print(f"\nDone. Wrote {len(all_rows)} rows to: {out_csv}")


if __name__ == "__main__":
    main()
