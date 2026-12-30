# DRIFT: do LLMs still understand you when you write casually?

[![check results](https://github.com/Parshvacancodeit/drift-llm-robustness/actions/workflows/check.yml/badge.svg)](https://github.com/Parshvacancodeit/drift-llm-robustness/actions/workflows/check.yml)

Ask someone if they like the beach and they say "I love getting sand between my toes". You hear yes. DRIFT tests whether a language model still hears yes when that answer is slangy, reworded or cut into fragments.

![Accuracy on original and casual wording for seven Qwen2.5 sizes](results/headline.png)

**What we found**

- **Every size gets worse.** All seven Qwen2.5-Instruct models, 0.5B to 72B, lose 8 to 17 accuracy points on the most casual wording.
- **Bigger is more accurate, not more robust.** The 72B model loses 13.9 points. The 0.5B model loses 10.3.
- **It is not just a yes/no bias.** AUC, which ignores that bias, drops significantly in 21 of 21 combinations of model and prompt wording.
- **Training on the task does not fix it.** RoBERTa, fine-tuned on this exact task, starts at 96.9% and still loses 14.7 points.
- **Words matter, punctuation does not.** Slang costs 7.5 points on average. Removing punctuation costs 0.4.

## Check the numbers yourself

All 123,333 raw predictions are in `results/preds`. No GPU or download needed:

```bash
pip install -r requirements.txt
python check_results.py        # recomputes the headline numbers in a few seconds
python analyze.py --boot 40    # rebuilds the tables and figures in about a minute, with rough error ranges
```

Or with Docker, without installing anything else:

```bash
docker build -t drift . && docker run --rm drift
```

The tables in `results/tables` use 2,000 bootstrap samples, which is the default and takes about 45 minutes on a laptop.

## How it works

| Step | What it does | File |
|---|---|---|
| 1 | Turn one row per question into one row per wording | `prepare_data.py` |
| 2 | Score each prompt by comparing P(Yes) and P(No) for the next token | `run_eval.py`, `drift_eval/` |
| 3 | Compare wordings with paired tests, bootstrap ranges and AUC | `analyze.py` |
| 4 | Train and score the RoBERTa baseline | `ft_prepare.py`, `roberta_baseline.py` |

Nothing is generated, so there is no parsing and every run repeats exactly. Each model was tested under seven conditions: the question three ways, the reply alone, and with one, three or five solved examples.

The casual wording is built in steps, so each change can be measured alone: slang, fragments, reframing and no punctuation (L1), slang with reframing (L2), and all three together (L3).

## Two checks that mattered

**A 4-bit model gave a different answer.** Qwen2.5-0.5B scored about 56% when loaded in 4-bit on a laptop and 74% in bf16. That gap is larger than the effect being measured, so every result here uses bf16.

**No leaks from the examples.** Solved examples come from the same pool as the test items. All 158,571 examples used were checked, and none came from its own test item. `check_results.py` repeats this check.

## Limits

- One model family, in English, on yes/no questions.
- The size of the drop changes with the prompt wording. That it drops does not.
- The 3B model says no far too often, so read its AUC, not its accuracy.
- A second person checked that each rewrite kept its meaning. We report no agreement score.

## Data

The questions come from [Circa](https://github.com/google-research-datasets/circa) (300) and [LUDWIG](https://huggingface.co/datasets/UCL-DARK/ludwig) (60). The 2,157 casual rewrites were written by hand by the team and are **not included here**. This repo has the labels, item ids and predictions, which is enough to reproduce every result. See [data/README.md](data/README.md).

## Credits

DRIFT was a six-person project for CSCI 544 at USC in Fall 2026. This repo holds the part I owned: evaluation, model loading and cluster runs. The rewritten dataset is the work of the whole team. Models ran on USC CARC A100 and L40S GPUs.

[Parshva Patel](https://parshvacancodeit.github.io) · [Case study](https://parshvacancodeit.github.io/work/drift.html)
