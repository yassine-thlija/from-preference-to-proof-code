from pathlib import Path

import pandas as pd

input_csv = "path/to/glannon_dataset.csv"

input_path = Path(input_csv)
output_path = input_path.parent / "glannon_only_questions.csv"

df = pd.read_csv(
    input_path,
    engine="python",
    on_bad_lines="skip",
)

normalized_to_original = {col.strip().lower(): col for col in df.columns}
title_col = normalized_to_original.get("question_title")
question_col = normalized_to_original.get("question_text")

if title_col is None:
    raise ValueError("Could not find a 'Question_Title' column in the input CSV.")

if question_col is None:
    raise ValueError("Could not find a 'Question_Text' column in the input CSV.")

questions_df = df[[title_col, question_col]].rename(
    columns={title_col: "Question_Title", question_col: "Question_Text"}
)
questions_df.to_csv(output_path, index=False)

print(f"Saved {len(questions_df)} rows with Question_Title and Question_Text to: {output_path}")
