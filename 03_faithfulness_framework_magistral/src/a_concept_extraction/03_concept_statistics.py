import json
from typing import Dict, Any

def average_values_per_top_level(data: Dict[str, Any]) -> float:
    """
    Calculate average count of first-level values for each top-level key.
    If a top-level value is a dict, its length is used; otherwise count it as 1.
    Returns 0.0 for empty input.
    """
    if not isinstance(data, dict) or not data:
        return 0.0
    counts = []
    for v in data.values():
        if isinstance(v, dict):
            counts.append(len(v))
        else:
            counts.append(1)
    return sum(counts) / len(counts)

def counts_per_top_level(data: Dict[str, Any]) -> Dict[str, int]:
    """
    Return a mapping from each top-level key to the number of its first-level values.
    If the top-level value is a dict, return its length; otherwise return 1.
    """
    if not isinstance(data, dict):
        return {}
    return {k: (len(v) if isinstance(v, dict) else 1) for k, v in data.items()}

def plot_counts(counts: Dict[str, int], out_path: str | None = None,
                figsize=(45, 6), rotate=45) -> None:
    """
    Create a bar chart of counts per top-level key.
    If out_path is provided, the plot is saved to that path; otherwise it is shown.
    Annotates each bar with its count in parentheses on top.
    """
    import matplotlib.pyplot as plt

    keys = list(counts.keys())
    vals = [counts[k] for k in keys]

    plt.figure(figsize=figsize)
    bars = plt.bar(range(len(keys)), vals, color="C0")
    plt.xticks(range(len(keys)), keys,fontsize=6, rotation=rotate, ha="right")
    plt.ylabel("Number of first-level values")
    plt.title("Counts per top-level key")

    # annotate each bar with its count in parentheses above the bar
    if vals:
        y_offset = max(vals) * 0.02  # small offset above bars
    else:
        y_offset = 0.1
    for i, v in enumerate(vals):
        plt.text(i, v + y_offset, f"[{v}]", ha="center", va="bottom", fontsize=6)

    plt.tight_layout()

    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()

if __name__ == "__main__":
    # Example: load JSON from a file and print the average and save a plot
    infile = "legal_concepts_json/legal_concepts_magistral_flattened.json"
    out_png = "count/counts_per_key.png"
    with open(infile, "r", encoding="utf-8") as f:
        obj = json.load(f)

    counts = counts_per_top_level(obj)
    print("Average first-level values per top-level key:", average_values_per_top_level(obj))
    print("Counts per key (sample):", dict(list(counts.items())[:10]))  # print first 10 for brevity

    # print keys with 4 or fewer values
    small_keys = [k for k, v in counts.items() if v <= 4]
    if small_keys:
        print(f"Keys with 4 or fewer values ({len(small_keys)}):")
        for k in small_keys:
            print(f"- {k} ({counts[k]})")
    else:
        print("No keys with 4 or fewer values found.")

    # Save diagram
    plot_counts(counts, out_path=out_png)
    print("Saved chart to:", out_png)