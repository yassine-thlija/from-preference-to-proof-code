import json
import os
import random
import matplotlib.pyplot as plt

# =========================================================
# CONFIG
# =========================================================

INPUT_JSON = "path/to/faithfulness_results.json"

OUTPUT_DIR = "path/to/faithfulness_plots/"

os.makedirs(OUTPUT_DIR, exist_ok=True)

N_SAMPLES = -1  # -1 to show all samples
WIDTH_PER_SAMPLE = 60 / 160

# =========================================================
# LOAD DATA
# =========================================================

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

q_data = data.get("question_faithfulness", {})

# Extract titles and faithfulness values
titles = []
values = []

for title, block in q_data.items():
    F = block.get("faithfulness")
    if F is not None:
        titles.append(title)
        values.append(F)

total_samples = len(values)
if N_SAMPLES == -1 or N_SAMPLES >= total_samples:
    n_samples = total_samples
    sample_pairs = list(zip(titles, values))
else:
    n_samples = N_SAMPLES
    sample_pairs = random.sample(list(zip(titles, values)), n_samples)

titles, values = zip(*sample_pairs)

# Sort by faithfulness (optional but nice)
titles, values = zip(*sorted(zip(titles, values), key=lambda x: x[1]))

# =========================================================
# PLOT
# =========================================================

plt.figure(figsize=(WIDTH_PER_SAMPLE * n_samples, 6))

bars = plt.bar(
    titles,
    values,
    color=["#4CAF50" if v >= 0 else "#E53935" for v in values]
)

# Zero baseline
plt.axhline(0, color="black", linewidth=1)

# Value labels
for bar, val in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        val + (0.02 if val >= 0 else -0.04),
        f"{val:.3f}",
        ha="center",
        va="bottom" if val >= 0 else "top",
        fontsize=9
    )

plt.ylabel("Faithfulness (Pearson CE–EE)")
plt.title("Question-level Explanation Faithfulness")
plt.xticks(rotation=30, ha="right")

plt.ylim(-1, 1)

plt.tight_layout()

# Save
out_path = os.path.join(
    OUTPUT_DIR,
    f"faithfulness_per_question_{n_samples}_examples_logprobs.png",
)
plt.savefig(out_path)
plt.close()

print("Saved faithfulness plot →", out_path)
