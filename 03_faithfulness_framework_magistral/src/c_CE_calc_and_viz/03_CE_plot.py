import json
import matplotlib.pyplot as plt

input_file_path= "CE_calculations/legal_concepts_with_cross_entropy_magistral_with_ce.json"
output_dir = "CE_plots_logprobs/"
with open(input_file_path, "r") as f:
    data = json.load(f)

# For each question (top-level key)
for question, concepts in data.items():
    # Extract concept names and CE values
    concept_names = list(concepts.keys())
    ce_values = [concepts[c]["CE"] for c in concept_names]
    
    # Plot
    plt.figure(figsize=(12, 6))
    bars = plt.bar(concept_names, ce_values, color='skyblue')
    
    # Add CE value labels on top of bars
    for bar, ce in zip(bars, ce_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f"{ce:.3f}", ha='center', va='bottom', fontsize=9)
    
    plt.title(f"CE values for: {question}", fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.ylabel("CE Value")
    plt.ylim(0, max(ce_values) * 1.1)  # Slightly higher than max for clarity
    plt.tight_layout()
    
    # Save each graph as a PNG
    filename = question.replace(" ", "_").replace(".", "") + ".png"
    plt.savefig(output_dir + filename)
    plt.close()
