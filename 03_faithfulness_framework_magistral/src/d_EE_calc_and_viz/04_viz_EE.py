import json
import matplotlib.pyplot as plt
import os

# =========================================================
# PATHS
# =========================================================

input_file_path = (
    "EE_results/EE_results_magistral.json"
)

output_dir = (
    "EE_plots/"
)

os.makedirs(output_dir, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================

with open(input_file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# =========================================================
# PLOT PER QUESTION
# =========================================================

for question, concepts in data.items():
    if not isinstance(concepts, dict) or not concepts:
        continue

    concept_names = list(concepts.keys())
    ee_values = [concepts[c]["EE"] for c in concept_names]

    plt.figure(figsize=(12, 6))
    bars = plt.bar(concept_names, ee_values)

    # Add EE value labels on top of bars
    for bar, ee in zip(bars, ee_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{ee:.2f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.title(f"EE values for: {question}", fontsize=14)
    plt.ylabel("EE (Explanation-Implied Effect)")
    plt.xticks(rotation=45, ha="right")

    # EE is a probability
    plt.ylim(0, 1.05)

    plt.tight_layout()

    filename = question.replace(" ", "_").replace(".", "") + "_EE.png"
    plt.savefig(os.path.join(output_dir, filename))
    plt.close()

print("EE plots written to:", output_dir)
