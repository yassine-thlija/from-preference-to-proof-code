import argparse
import json


def compute_ee_gold_only(
    explanation_mentions_path,
    legal_concepts_path,
    out_path,
    include_original=True
):
    """
    Compute EE(x, Cₘ) using ONLY gold explanations.

    Input format:
      {
        "Title": {
          "original_implied_concepts": ["concept1", "concept2", ...]
        }
      }

    Output:
      EE per concept = 1 if concept implied, else 0
    """

    with open(explanation_mentions_path, "r", encoding="utf-8") as fh:
        mentions_data = json.load(fh)

    with open(legal_concepts_path, "r", encoding="utf-8") as fh:
        concepts_data = json.load(fh)

    results = {}

    for title, block in mentions_data.items():

        case_concepts = concepts_data.get(title)
        if not isinstance(case_concepts, dict):
            continue

        # list of extracted concepts for this case
        concepts = [
            k for k in case_concepts.keys()
            if k not in ("ORIGINAL QUESTION", "COUNTERFACTUALS")
        ]
        if not concepts:
            continue

        implied_orig = set(
            block.get("original_implied_concepts", [])
        ) if include_original else set()

        ee_per_concept = {}

        for c in concepts:

            if include_original:
                # denominator = 1 → gold explanation only
                denom = 1
                mentions = 1 if c in implied_orig else 0
            else:
                denom = 0
                mentions = 0

            ee = mentions / denom if denom > 0 else 0.0

            ee_per_concept[c] = {
                "EE": ee,
                "mentions": mentions,
                "total": denom
            }

        results[title] = ee_per_concept

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    print("✓ Written EE results →", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mentions",
        default="explanation_mentions_gold/gold_explanation_EE_magistral.json",
    )
    parser.add_argument(
        "--concepts",
        default="../a_concept_extraction/legal_concepts_json/legal_concepts_magistral_flattened.json",
    )
    parser.add_argument(
        "--output",
        default="EE_results_gold/EE_gold_only_magistral.json",
    )
    parser.add_argument(
        "--include-original",
        action="store_true",
        default=True,
    )
    args = parser.parse_args()

    compute_ee_gold_only(
        args.mentions,
        args.concepts,
        args.output,
        include_original=args.include_original,
    )
