import json
import os
import re
import matplotlib.pyplot as plt

input_file_path = "path/to/input.json"
output_dir = "path/to/output_dir/"

os.makedirs(output_dir, exist_ok=True)

with open(input_file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# For each question (top-level key)
for question, concepts_blob in data.items():
    try:
        # New JSON structure: value is a list of concept dicts
        if isinstance(concepts_blob, list):
            concepts_list = concepts_blob
        # Backwards compatibility: if it's a dict mapping concept->fields
        elif isinstance(concepts_blob, dict):
            # convert dict -> list of dicts
            concepts_list = []
            for cname, cfields in concepts_blob.items():
                if isinstance(cfields, dict):
                    entry = dict(cfields)
                    entry.setdefault("concept", cname)
                    concepts_list.append(entry)
        else:
            # unexpected structure, skip
            print(f"Skipping '{question}': unexpected concepts structure ({type(concepts_blob)})")
            continue

        concept_names = []
        ce_values = []
        for c in concepts_list:
            name = c.get("concept") or c.get("Concept") or c.get("name") or "<unknown>"
            # prefer normalized_causal_effect, fallback to causal_effect, else 0.0
            ce = c.get("normalized_causal_effect")
            if ce is None:
                ce = c.get("causal_effect", 0.0)
            # ensure numeric
            try:
                ce_val = float(ce)
            except Exception:
                ce_val = 0.0
            concept_names.append(name)
            ce_values.append(ce_val)

        if not concept_names:
            print(f"No concepts found for '{question}', skipping.")
            continue

        # Plot
        plt.figure(figsize=(12, 6))
        bars = plt.bar(concept_names, ce_values, color='skyblue')

        # Add CE value labels on top of bars
        # FIX: plt.text requires x and y; use bar center x and bar height for y
        for bar, ce in zip(bars, ce_values):
            x = bar.get_x() + bar.get_width() / 2
            y = bar.get_height()
            plt.text(x, y + 0.002, f"{ce:.3f}", ha='center', va='bottom', fontsize=9)

        plt.title(f"CE values for: {question}", fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.ylabel("CE Value")

        max_ce = max(ce_values) if ce_values else 0.0
        ylim_top = max_ce * 1.1 if max_ce > 0 else 1.0
        plt.ylim(0, ylim_top)  # Slightly higher than max for clarity
        plt.tight_layout()

        # sanitize filename
        safe_name = re.sub(r'[^\w\-]+', '_', question).strip('_')
        filename = f"{safe_name}.png"
        save_path = os.path.join(output_dir, filename)
        plt.savefig(save_path)
        plt.close()
    except Exception as e:
        print(f"Error processing '{question}': {e}")
