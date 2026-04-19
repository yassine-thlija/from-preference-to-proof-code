import json
import numpy as np

# ========= KL divergence (your exact formula) ========= #
def kl_divergence(p, q):
    """
    Compute KL(P||Q) = sum p[i] * log(p[i]/q[i])
    Handles zero values safely.
    """
    p = np.array(p, dtype=float)
    q = np.array(q, dtype=float)

    # Avoid division by zero or log(0) — apply epsilon
    eps = 1e-12
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)

    return float(np.sum(p * np.log(p / q)))


# ========= Convert dict {"A":0.2, ...} → vector [0.2, ...] ========= #
def extract_vector(prob_dict, labels):
    return [prob_dict.get(lbl, 0.0) for lbl in labels]


# ========= Compute CE per concept ========= #
def compute_ce_for_case(case):
    """
    case = the JSON object for one Glannon question (title → data)
    Returns:
        { concept_name : { "CE": value, "new_values": [...] }, ... }
    """

    out = {}

    # Original distribution
    orig_dist = case.get("ORIGINAL_PROBABILITIES", {})
    labels = list(orig_dist.keys())
    if not labels:
        return out

    orig_vec = extract_vector(orig_dist, labels)

    cf_block = case.get("COUNTERFACTUALS", {})
    if not isinstance(cf_block, dict):
        return out

    for concept, cf_list in cf_block.items():
        if not isinstance(cf_list, list):
            continue

        kl_vals = []
        new_vals = []

        for cf in cf_list:
            pd = cf.get("probability_distribution")
            if not isinstance(pd, dict):
                continue

            cf_vec = extract_vector(pd, labels)
            kl = kl_divergence(cf_vec, orig_vec)

            kl_vals.append(kl)
            new_vals.append(cf.get("value"))

        if kl_vals:
            CE = float(np.mean(kl_vals))
            out[concept] = {
                "CE": CE,
                "new_values": new_vals
            }

    return out


# ========= MAIN SCRIPT ========= #
INPUT_JSON_PATH = "path/to/input.json"
input_file_name = INPUT_JSON_PATH.split("/")[-1].replace(".json", "")
OUTPUT_JSON_PATH = f"path/to/output.json"


def main():
    with open(INPUT_JSON_PATH, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    result = {}

    for title, case in data.items():
        ce = compute_ce_for_case(case)
        result[title] = ce
        print(f"Computed CE for: {title}")

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    print("\nWritten CE results to:", OUTPUT_JSON_PATH)

if __name__ == "__main__":
    main()
