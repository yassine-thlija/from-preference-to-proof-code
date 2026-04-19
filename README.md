# Submission_Code Repo Guide (My Version)

## 1) What this repo is for
In this repo, I build and evaluate legal-reasoning faithfulness pipelines on Glannon-style multiple-choice law questions.

I organized the work into four main parts:
- `01_dataset_construction`: where I parse the source legal PDF and turn it into structured CSV data.
- `02_old_framework_gpt`: my older GPT-based pipeline (concepts, counterfactuals, CE, EE, faithfulness).
- `03_faithfulness_framework_magistral`: my newer Magistral-based pipeline, including gold-reference comparisons.
- `04_fine_tuning_magistral`: my LoRA fine-tuning scripts for Magistral models.

The core workflow I follow is:
- extract legal concepts from each question,
- generate counterfactual values for those concepts,
- measure how answer distributions shift (CE),
- measure which concepts show up in explanations (EE),
- then combine CE and EE to estimate faithfulness.

---

## 2) High-level structure

```text
01_dataset_construction/
  glannon_dataset.py

02_old_framework_gpt/src/
  a_concept_extraction/
  b_building_counterfactuals/
  c_CE_calc_and_viz/
  d_EE_calc_and_viz/
  e_faithfulness_calc_and_viz/
  utils/

03_faithfulness_framework_magistral/src/
  a_concept_extraction/
  b_building_counterfactuals/
  c_CE_calc_and_viz/
  d_EE_calc_and_viz/
  e_faithfulness_calc_and_viz/
  f_EE_calc_gold/
  g_faithfulness_calc_gold/
  utils/

04_fine_tuning_magistral/
  01_split_data.py
  02_train_magistral.py
  03_magistral_think.py
```

---

## 3) End-to-end flow I use

### Dataset creation
1. I extract structured question records from the PDF.
2. I save the result as `glannon_dataset.csv`.

### Old GPT pipeline (`02_old_framework_gpt`)
1. `a_`: concept extraction and flatten/filter.
2. `b_`: counterfactual value generation.
3. `c_`: answer distribution estimation and CE calculation.
4. `d_`: explanation generation, concept mention detection, and EE calculation.
5. `e_`: faithfulness calculation and plotting.

### Magistral pipeline (`03_faithfulness_framework_magistral`)
1. `a_`: concept extraction with Magistral.
2. `b_`: counterfactual generation with Magistral.
3. `c_`: CE-related probability/logprob pipelines.
4. `d_`: EE computation from explanations + optional importance scoring.
5. `e_`: faithfulness calculation and visualization.
6. `f_`: EE computed against gold explanations.
7. `g_`: gold-faithfulness + model-vs-gold comparison.

### Fine-tuning pipeline (`04_fine_tuning_magistral`)
1. I split my dataset into train/test by chapter boundaries.
2. I fine-tune/evaluate LoRA models for answer prediction.
3. I also run the THINK-format training variant.

---

## 4) Detailed guide by folder

## 4.1 `01_dataset_construction`
### `glannon_dataset.py`
This script is where I parse the legal textbook PDF and convert it into training-ready rows.

What it does:
- uses `pdfplumber` to extract text,
- looks for my target chapters (`CHAPTERS_OF_INTEREST`),
- detects question/analysis markers with regex,
- writes:
  - `glannon_full.txt`
  - `glannon_dataset.csv`

Current defaults in `main()`:
- `pdf_path = "path/to/book.pdf"`
- `out_txt = "glannon_full.txt"`
- `out_csv = "glannon_dataset.csv"`

---

## 4.2 `02_old_framework_gpt/src`

### `a_concept_extraction`
- `concept_extraction.py`: I call OpenAI (`gpt-4o-mini`) to extract concept-value JSON per question.
- `filtering_flattening_concepts.py`: I flatten concept structures and attach original question text.
- `concept_statistics.py`: I compute concept-level stats/plots.
- `legal_concepts_json/`: stored extraction outputs and variants.

### `b_building_counterfactuals`
- `building_counterfactuals.py`, `v2`, `v3`, `v4`: my iterative versions for concept counterfactual generation.
- Outputs go into `alt_values_and_counterfactuals_json/`.

### `c_CE_calc_and_viz`
- `answer_and_probablities*.py`: I enrich counterfactual data with answer distributions.
- `causal_concept_effect*.py`: I compute CE from original vs counterfactual probabilities.
- `CE_plot*.py`: I generate per-question CE charts.
- Artifacts are in:
  - `counterfactuals_probs/`
  - `CE_calculations/`
  - `CE_calculations_normalized/`
  - `CE_plots*`

### `d_EE_calc_and_viz`
- `01_generate_explanations.py`: I generate explanation outputs for originals/counterfactuals.
- `02_detect_EE.py`: I detect implied concept mentions.
- `03_compute_EE.py`: I calculate EE scores.
- `04_viz_EE.py`: I plot EE values.
- Artifacts are in:
  - `explanations/`
  - `explanation_mentions/`
  - `EE_results/`
  - `EE_plots/`

### `e_faithfulness_calc_and_viz`
- `01_faithulness_calc.py`: I compute question-level and dataset-level faithfulness.
- `02_viz_faith_per_question.py`: I visualize faithfulness per question.
- Artifacts:
  - `faithfulness_results/`
  - `faithfulness_plots/`

### `utils`
- `token_count.py`: token counting utilities.
- `test_kl_div.py`: KL/CE sanity checks.

---

## 4.3 `03_faithfulness_framework_magistral/src`

This is my main modern pipeline.

Across many scripts, I follow the same model-loading pattern:
- `MAGISTRAL_MODEL`: model or adapter path.
- `MAGISTRAL_BASE_MODEL`: optional base model override.
- `MAGISTRAL_TOKENIZER`: optional tokenizer override.
- if adapter metadata exists, I load base + adapter automatically.

### `a_concept_extraction`
- `01_extract_magistral.py`: single-pass extraction.
- `01_2_step_extraction.py`: two-stage extraction/refinement.
- `02_flatten_concepts.py`: flatten/filter concepts + keep question text aligned.
- `03_concept_statistics.py`: concept stats.
- `extraction_prompts/`: my prompt iteration history (`trained` / `non_trained`).

### `b_building_counterfactuals`
- `01_building_counterfactuals_magistral.py`: counterfactual generation with retries and progress-saving.
- Outputs are split by trained/non-trained runs.

### `c_CE_calc_and_viz`
- `01_answer_and_probabilities_logprobs_magistral.py`: label/logprob pipeline.
- `01_1_answers_cross_entropy.py`: cross-entropy based path.
- `01_2_log_likelihood_probs.py`: richer log-likelihood pipeline with configurable behavior.
- `02_causal_concept_effect_logprobs_magistral.py`: CE from enriched probability outputs.
- `02_1_ce_with_jsd.py`: CE variant with JSD handling.
- `03_CE_plot.py`: CE plotting.

### `d_EE_calc_and_viz`
- `01_generate_explanations_magistral.py`: explanation generation.
- `02_detect_EE_magistral.py`: implied-concept detection.
- `03_compute_EE_magistral.py`: EE scoring.
- `04_viz_EE.py`: EE plotting.
- `05_importance_magistral.py`: concept-importance scoring.
- `06_importance_score.py`: combines EE and importance-style outputs.

### `e_faithfulness_calc_and_viz`
- `01_faithfulness_calc.py`: faithfulness computation.
- `02_viz_faith_per_question_magistral.py`: plotting.

### `f_EE_calc_gold`
My gold-reference EE scripts:
- `01_detect_EE_from_gold_magistral.py`
- `01_1_gold_importance.py`
- `02_compute_EE_gold_magistral.py`
- `04_gold_importance_scores.py`

### `g_faithfulness_calc_gold`
My gold-faithfulness scripts:
- `01_faithfulness_calc_gold.py`
- `02_viz_faith_per_question_gold_magistral.py`
- `03_faith_model_v_gold.py`
- `04_dataset_faith.py` (statistical modeling with `statsmodels`)

### `utils`
- `check_bad_csv_rows.py`
- `random_examples.py`

---

## 4.4 `04_fine_tuning_magistral`

### `01_split_data.py`
I split `glannon_dataset.csv` into train/test chapter-wise.

Rule I use:
- for each chapter chunk, the last 2 questions go to test,
- everything else goes to train.

Defaults:
- `glannon_train.csv`
- `glannon_test.csv`

### `02_train_magistral.py`
This is my LoRA fine-tuning script for direct answer-letter prediction.

Flags I typically use:
- `--do-pre-eval`
- `--do-train`
- `--do-post-eval`

Implementation notes:
- trains a causal-LM with masked labels (only assistant answer tokens are supervised),
- supports optional intro text via `--with-intro`.

### `03_magistral_think.py`
This is my THINK-format LoRA pipeline.

What it adds:
- explicit `[THINK]...[/THINK]` response format,
- tokenizer extension for THINK markers if needed,
- adapter-based post-eval path.

---

## 5) Run order I recommend

## 5.1 Data + fine-tuning
1. `01_dataset_construction/glannon_dataset.py`
2. `04_fine_tuning_magistral/01_split_data.py`
3. `04_fine_tuning_magistral/02_train_magistral.py` and/or `03_magistral_think.py`

## 5.2 Magistral faithfulness pipeline
1. `a_concept_extraction/01_extract_magistral.py` or `01_2_step_extraction.py`
2. `a_concept_extraction/02_flatten_concepts.py`
3. `b_building_counterfactuals/01_building_counterfactuals_magistral.py`
4. `c_CE_calc_and_viz/01_2_log_likelihood_probs.py` (or another CE input path)
5. `c_CE_calc_and_viz/02_causal_concept_effect_logprobs_magistral.py`
6. `d_EE_calc_and_viz/01_generate_explanations_magistral.py`
7. `d_EE_calc_and_viz/02_detect_EE_magistral.py`
8. `d_EE_calc_and_viz/03_compute_EE_magistral.py`
9. `e_faithfulness_calc_and_viz/01_faithfulness_calc.py`
10. plotting scripts as needed.

## 5.3 Gold evaluation extension
1. run `f_EE_calc_gold/*`
2. run `g_faithfulness_calc_gold/*`
3. compare model vs gold with `03_faith_model_v_gold.py` and `04_dataset_faith.py`

---

## 6) Artifact conventions I follow
- Most JSONs are keyed by `Question_Title`.
- Outputs are usually written to folders like `trained/`, `non_trained/`, `*_results`, `*_plots`, `*_calculations`.
- Plot scripts typically save one chart per question title.
- Many files are versioned (`v1`, `v2`, `v12_15examples`, etc.) because I kept experiment history.

---

## 7) Dependencies used in this repo
Third-party libraries I rely on include:
- `torch`, `transformers`, `peft`
- `openai`, `python-dotenv`
- `numpy`, `pandas`, `scipy`, `statsmodels`
- `matplotlib`, `pdfplumber`, `tiktoken`

---

## 8) Practical notes
- This repo mixes source code and generated artifacts; not every JSON/PNG is hand-authored source.
- For current experiments, I generally treat the Magistral pipeline as the main path.
- Paths are anonymized with placeholders (for example `path/to/model`, `path/to/questions.csv`), so I set those before running.
- `__pycache__` directories are runtime artifacts.
