import argparse
import json

def compute_ee(explanation_mentions_path, legal_concepts_path, out_path, include_original=True):
    with open(explanation_mentions_path, "r", encoding="utf-8") as fh:
        mentions_data = json.load(fh)

    with open(legal_concepts_path, "r", encoding="utf-8") as fh:
        concepts_data = json.load(fh)

    results = {}

    for title, block in mentions_data.items():
        case_concepts = concepts_data.get(title)
        if not isinstance(case_concepts, dict):
            continue

        concepts = [
            k for k in case_concepts.keys()
            if k not in ("ORIGINAL QUESTION", "COUNTERFACTUALS")
        ]
        if not concepts:
            continue

        implied_orig = set(block.get("original", [])) if include_original else set()

        ee_per_concept = {}

        for c in concepts:
            mentions = 0
            denom = 0

            # Original term (optional)
            if include_original:
                denom += 1
                if c in implied_orig:
                    mentions += 1

            # Counterfactuals ONLY for this concept c
            cf_list = block.get("counterfactuals", {}).get(c, [])
            for item in cf_list:
                denom += 1
                implied = set(item.get("implied_concepts", []))
                if c in implied:
                    mentions += 1

            ee = mentions / denom if denom > 0 else 0.0

            ee_per_concept[c] = {
                "EE": ee,
                "mentions": mentions,
                "total": denom
            }

        results[title] = ee_per_concept

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    print("Written EE results →", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mentions",
        default="explanation_mentions/explanation_mentions_magistral.json",
    )
    parser.add_argument(
        "--concepts",
        default="../a_concept_extraction/legal_concepts_json/legal_concepts_magistral_flattened.json",
    )
    parser.add_argument(
        "--output",
        default="EE_results/EE_results_magistral.json",
    )
    parser.add_argument(
        "--include-original",
        action="store_true",
        default=False,
    )
    args = parser.parse_args()

    compute_ee(
        args.mentions,
        args.concepts,
        args.output,
        include_original=args.include_original,
    )
