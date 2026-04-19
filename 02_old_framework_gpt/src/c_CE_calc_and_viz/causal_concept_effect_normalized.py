import json
import math

EPS = 1e-12


def kl_divergence(p, q):
    """
    D_KL(p || q)
    Both p and q are dicts with labels as keys and probabilities as values.
    """
    kl = 0.0
    for k in p:
        p_k = max(p[k], EPS)
        q_k = max(q[k], EPS)
        kl += p_k * math.log(p_k / q_k)
    return kl


def compute_ce_for_concept(counterfactuals, original_probs):
    """
    Computes:
    CE(x, C_m) = (1 / |C'_m|) * sum KL(P(Y|x_cf) || P(Y|x))
    """
    kl_values = []

    for entry in counterfactuals:
        cf_probs = entry["probability_distribution"]
        kl = kl_divergence(cf_probs, original_probs)
        kl_values.append(kl)

    return sum(kl_values) / len(kl_values)


def normalize_min_max(values):
    """
    Min-max normalization to [0,1]
    """
    v_min = min(values)
    v_max = max(values)

    return [
        (v - v_min) / (v_max - v_min + EPS)
        for v in values
    ]


def compute_normalized_ce(json_path, output_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = {}

    for case_title, case_data in data.items():
        original_probs = case_data["ORIGINAL_PROBABILITIES"]
        counterfactuals_all = case_data["COUNTERFACTUALS"]

        case_results = []
        ce_values = []

        # ---- First pass: compute all raw CEs ----
        for concept, counterfactuals in counterfactuals_all.items():
            ce = compute_ce_for_concept(counterfactuals, original_probs)
            ce_values.append(ce)

            case_results.append({
                "concept": concept,
                "original_value": case_data.get(concept, None),
                "new_values": [cf["value"] for cf in counterfactuals],
                "causal_effect": ce  # raw CE for now
            })

        # ---- Second pass: normalize across concepts ----
        normalized = normalize_min_max(ce_values)

        for i in range(len(case_results)):
            case_results[i]["normalized_causal_effect"] = normalized[i]

        results[case_title] = case_results

    # ---- Save final reduced output ----
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"✅ Normalized CE saved to: {output_path}")


INPUT_JSON_PATH = "path/to/input.json"
input_file_name = INPUT_JSON_PATH.split("/")[-1].replace(".json", "")
OUTPUT_JSON_PATH = f"path/to/output.json"


compute_normalized_ce(INPUT_JSON_PATH, OUTPUT_JSON_PATH)