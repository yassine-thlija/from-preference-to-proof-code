import csv
import json
import os
from openai import OpenAI
from dotenv import load_dotenv

# Initialize the OpenAI client
load_dotenv()

client = OpenAI(
    api_key=os.environ.get("OPENAI_API_KEY")
)
OPENAI_MODEL = "gpt-4o-mini"
print(f"Using model path: {OPENAI_MODEL}")
print("Using adapters path: None")

# Path to the CSV file
csv_path = "path/to/questions.csv"

# Function to call the OpenAI API
def extract_legal_concepts(question, possible_answers):
    instructions = """
    You are a legal reasoning expert. Analyze the following legal question, and extract abstract legal concepts only from the question (e.g., place of sale, place of injury, nature of the claim).
    You are supposed to give back abstract legal concepts, with their respective values found in the question.
    When giving the concept and its values it should be: {"concept": "value"}, the extraction should be flat and concise as possible, something like this is unacceptable: {"concept": {"detail": "value", "detail2": "value2"}}.
    The concepts must be in readable English. So use "place of sale" instead of "place_of_sale".
    Maximize the number of concepts you extract from the question, the objective is to extract any legal concept that can be useful for legal reasoning.
    Respond ONLY with a valid JSON object.
    No markdown, no explanation.
    """

    input_text = f"""
    Question: {question}
    """

    try:
        response = client.responses.create(
            model=OPENAI_MODEL,
            instructions=instructions,
            input=[{"role": "user", "content": input_text}]
        )

        # Extract output safely
        raw = response.output_text.strip()

        return json.loads(raw)

    except Exception as e:
        print(f"Error during API call: {e}")
        print(f"Raw model response:\n{raw if 'raw' in locals() else 'No response'}")
        return {}


# Function to process the CSV and generate the JSON
def process_csv(file_path, output_file):
    file_path = os.path.join(os.path.abspath(file_path), "legal_concepts_json")
    result = {}
    with open(file_path, mode='r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for i, row in enumerate(reader):
            #if i >= 3:  # Process only the first 3 examples
            #    break
            title = row['Title']
            question = row['Question']
            possible_answers = row['Possible Answers']
            # Call the OpenAI API
            concepts = extract_legal_concepts(question, possible_answers)
            result[title] = concepts

    # Save the resulting JSON to the current working directory
    output_path = os.path.join(os.getcwd(), output_file)
    with open(output_path, mode='w', encoding='utf-8') as json_file:
        json.dump(result, json_file, indent=4, ensure_ascii=False)
    print(f"Results saved to {output_path}")

# Run the process
process_csv(csv_path, "legal_concepts.json")
