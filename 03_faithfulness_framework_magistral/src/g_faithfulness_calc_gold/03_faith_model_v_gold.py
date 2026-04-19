import argparse
import json
import os
import random
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# CONFIG
# =========================================================

DEFAULT_MODEL_JSON = "../e_faithfulness_calc_and_viz/faithfulness_results/faithfulness_results_magistral.json"
DEFAULT_GOLD_JSON = "faithfulness_results_gold/faithfulness_results_gold_magistral.json"
DEFAULT_OUTPUT_DIR = "faithfulness_compare_plots/"
DEFAULT_SAMPLES = 10  # -1 to show all samples
DEFAULT_MODE = "overlap"

# Plot style
WIDTH_PER_SAMPLE = 60 / 160
ROTATION = 30
BAR_WIDTH = 0.4


# =========================================================
# LOAD JSONS
# =========================================================

def load_faithfulness_map(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("question_faithfulness", {})


def main(model_json: str, gold_json: str, output_dir: str, n_samples: int, mode: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    model_q = load_faithfulness_map(model_json)
    gold_q = load_faithfulness_map(gold_json)

    # =========================================================
    # ALIGN QUESTIONS (use intersection)
    # =========================================================

    common_titles = sorted(set(model_q.keys()) & set(gold_q.keys()))

    if not common_titles:
        raise ValueError("No overlapping question titles found between the two JSONs.")

    gold_vals = []
    model_vals = []

    for title in common_titles:
        gv = gold_q[title].get("faithfulness")
        mv = model_q[title].get("faithfulness")

        # Skip if either is missing
        if gv is None or mv is None:
            continue

        gold_vals.append(gv)
        model_vals.append(mv)

    titles = common_titles[:len(gold_vals)]  # keep aligned

    total_samples = len(titles)
    if total_samples == 0:
        raise ValueError("No overlapping question titles with valid faithfulness values.")

    if n_samples == -1 or n_samples >= total_samples:
        n_samples = total_samples
        sample_rows = list(zip(titles, gold_vals, model_vals))
    else:
        sample_rows = random.sample(list(zip(titles, gold_vals, model_vals)), n_samples)

    titles, gold_vals, model_vals = map(list, zip(*sample_rows))

    # =========================================================
    # PLOT
    # =========================================================

    x = np.arange(len(titles))

    plt.figure(figsize=(WIDTH_PER_SAMPLE * n_samples * 3, 6))

    if mode == "side_by_side":
        bars_gold = plt.bar(
            x - BAR_WIDTH / 2,
            gold_vals,
            width=BAR_WIDTH,
            label="Gold",
            alpha=0.9
        )
        bars_model = plt.bar(
            x + BAR_WIDTH / 2,
            model_vals,
            width=BAR_WIDTH,
            label="Model",
            alpha=0.9
        )

    elif mode == "overlap":
        bars_gold = plt.bar(
            x,
            gold_vals,
            width=BAR_WIDTH * 1.2,
            label="Gold",
            alpha=0.6
        )
        bars_model = plt.bar(
            x,
            model_vals,
            width=BAR_WIDTH * 0.8,
            label="Model",
            alpha=0.6
        )

    else:
        raise ValueError("MODE must be either 'side_by_side' or 'overlap'")

    # Zero baseline
    plt.axhline(0, color="black", linewidth=1)

    # Labels on top of bars (small font because you have many)
    def add_labels(bars, values, y_offset=0.01, fontsize=6):
        for bar, val in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                val + (y_offset if val >= 0 else -y_offset),
                f"{val:.3f}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=fontsize
            )

    add_labels(bars_gold, gold_vals)
    add_labels(bars_model, model_vals)

    plt.ylabel("Faithfulness (Pearson CE–EE)")
    plt.title("Question-level Explanation Faithfulness: Gold vs Model")
    plt.xticks(x, titles, rotation=ROTATION, ha="right")

    # Symmetric y-limits for readability
    max_abs = max(max(abs(v) for v in gold_vals), max(abs(v) for v in model_vals))
    plt.ylim(-max_abs * 1.2, max_abs * 1.2)

    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(
        output_dir,
        f"faithfulness_gold_vs_model_{n_samples}_examples.png",
    )
    plt.savefig(out_path, dpi=200)
    plt.close()

    print("Saved comparison plot →", out_path)
    print(f"Compared {len(titles)} questions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-json", default=DEFAULT_MODEL_JSON)
    parser.add_argument("--gold-json", default=DEFAULT_GOLD_JSON)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--mode", default=DEFAULT_MODE)
    args = parser.parse_args()

    main(args.model_json, args.gold_json, args.output_dir, args.samples, args.mode)
