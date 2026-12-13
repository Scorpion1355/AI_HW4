---
title: "Homework 4 -- Solving Ukrainian math problems with Gemma"
author: "Yulian Zaiats"
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Introduction

Two of the problems my model struggled with were simple divisions by ten. It dropped the remainder both times, even though it had access to a calculator. That illustrates one of the harder parts of solving Ukrainian school math problems with a language model. The model has to choose the right calculation and express the answer in the form the scorer expects. I compared several ways to teach Gemma both skills.

## Method

### Data and evaluation

I split the 1,526 problems into 1,102 for training, 118 for development and 306 for validation. To keep duplicates from crossing splits, I grouped identical statements after normalizing Unicode and whitespace, regardless of their skill labels. Similar wording could still appear in different splits. I drew all prompt examples from the training set. Accuracy depended on an exact match after normalization. For example, the scorer accepts 2/4 for 1/2 but counts 0.5 as a different answer.

### Prompting and model choice

I tested four prompts with Gemma 3 4B IT and MamayLM. The first asked for just the answer and the second for step-by-step reasoning. The third included two worked examples, while the fourth asked for an expression a calculator could evaluate. Reasoning worked best for both models on validation (Appendix A). I chose Gemma for fine-tuning based on the development results, where it solved 103 of 118 problems with reasoning, compared with 53 for MamayLM.

### Fine-tuning and distillation

I froze Gemma’s 4-bit weights and trained rank-16 LoRA adapters. I used Qwen3-4B-Instruct-2507 as a teacher to generate programs and kept only those that produced the reference answer when I ran them. After training on a mix of programs and reasoning examples, I continued for 64 updates on real problems alone. I call this version Candidate B.

To train B-distill, I reused 1,013 programs that B got right on its first try and added 54 corrections. I gave extra weight to the 31 problems B still got wrong after its fallback, showing each correction four times. With 120 reasoning examples included, this came to 1,280 training examples over 80 updates.

### Final inference

I ran the two adapters separately. Each had 128 tokens to write a JSON object specifying the expression and answer format. If the calculator couldn’t parse or evaluate it, I gave the adapter 160 tokens to solve the problem step by step. If both attempts failed, the system returned zero.

I kept Candidate B’s answer if it was a reduced noninteger fraction. Otherwise, I used B-distill’s answer. If neither gave a fraction, I looked for training problems with matching wording and similar digit lengths. When all the closest matches required fractions, B-distill tried a shorter calculator prompt. I accepted the new answer only if it was a valid noninteger fraction.

## Results

### Main comparison

On validation, Gemma solved 265 of 306 problems with reasoning alone. Asking it to use the calculator first and reason if that failed raised the score to 267. The biggest jump came with fine-tuning. Candidate B solved 297 problems and B-distill solved 300. Keeping B’s fractions added one correct answer. The retry fixed both divisions by ten from the introduction, bringing the total to 303/306 (99.02%), or 38 more correct answers than reasoning alone.

### Unsuccessful experiments and error analysis

Showing two worked examples hurt both models. The scorer couldn’t extract a valid answer from 216 of Gemma’s 306 responses, and MamayLM hit the token limit 291 times. Structural retrieval tied Candidate B. Masked retrieval cost one correct development answer.

**GRPO.** I tried group relative policy optimization to improve Candidate B’s reasoning. I sampled four solutions per training problem and rewarded exact answers. Only 30 of 128 groups contained both correct and incorrect solutions, so the model rarely had a better answer to learn from. With the same reasoning prompt, validation accuracy fell from 210/306 to 207/306.

**Synthetic data.** I generated new problems in code and used Qwen to phrase them in Ukrainian. I kept a problem only if both Qwen’s reasoning and a calculator agreed with the computed answer. I then replaced 256 of 1,024 real examples with synthetic ones. Both runs started from the same checkpoint and trained for 64 updates. The swap fixed five mistakes but introduced five others, leaving both runs at 279/306.

The final system solved every problem in 26 of 29 skills. On a question asking for the mean of five values, it returned their sum. The other two errors were a fractional part greater than one and a mass conversion factor ten times too small.

## Conclusion

The calculator helped most once Gemma learned to write reliable expressions. I would next check whether each answer makes sense for the question. A fractional part, for instance, must be less than one. Since I used validation results to choose between versions, I’d want a fresh test set to estimate how well the system generalizes.

## Reproduction and selected submissions

Open [homework4.ipynb](https://github.com/Scorpion1355/AI_HW4/blob/code/release/final_notebook/homework4.ipynb) on a BF16-capable CUDA GPU. Supply the course CSVs and pinned Gemma checkpoint. Set HW4_ADAPTER_B and HW4_ADAPTER_DISTILL to the corresponding adapter paths. Set HW4_MODE to validation and run all cells to reproduce the scores. Switch to full and rerun to generate my first choice, submission_fraction_retry.csv, and the alternative, submission_fraction_backup.csv.

## References

- Scorpion1355 · [Candidate B](https://huggingface.co/Scorpion1355/gemma-3-4b-ukrainian-math-b) and [B-distill](https://huggingface.co/Scorpion1355/gemma-3-4b-ukrainian-math-distill)
- [Google · Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it)
- [INSAIT · MamayLM](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0)
- [Qwen · Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)

## Appendix A. Prompting results

| Strategy | Gemma | MamayLM |
| --- | ---: | ---: |
| Direct | 56.21% | 31.70% |
| Reasoning | 86.60% | 36.60% |
| Few-shot | 17.97% | 3.27% |
| Calculator | 60.78% | 18.63% |

## Appendix B. Fine-tuned systems

| Model | Validation | Accuracy |
| --- | ---: | ---: |
| Best base prompting | 265/306 | 86.60% |
| Candidate B | 297/306 | 97.06% |
| B-distill | 300/306 | 98.04% |
| Fraction backup | 301/306 | 98.37% |
| Fraction retry | 303/306 | **99.02%** |

## Appendix C. Additional experiments

| Experiment | Baseline | Result |
| --- | ---: | ---: |
| Synthetic training | 279/306 | 279/306 |
| GRPO reasoning | 210/306 | 207/306 |
| Agreement switching | 297/306 | 296/306 |
| Structural retrieval | 297/306 | 297/306 |
| Masked retrieval | 117/118 | 116/118 |

## Appendix D. Accuracy by skill

| Skill | Correct | Accuracy |
| --- | ---: | ---: |
| Arithmetic mean | 11/12 | 91.67% |
| Decimal addition | 11/11 | 100.00% |
| Scaling decimals by powers of ten | 12/12 | 100.00% |
| Decimal subtraction | 12/12 | 100.00% |
| Equations with addition or subtraction | 12/12 | 100.00% |
| Equations with multiplication or division | 11/11 | 100.00% |
| Improper fractions and mixed numbers | 6/7 | 85.71% |
| Reducing fractions | 11/11 | 100.00% |
| Rectangle and square area | 3/3 | 100.00% |
| Rectangle and square perimeter | 3/3 | 100.00% |
| Volume of a rectangular prism | 9/9 | 100.00% |
| Motion problems | 12/12 | 100.00% |
| Multi-digit addition | 12/12 | 100.00% |
| Multi-digit division | 12/12 | 100.00% |
| Division with remainder | 12/12 | 100.00% |
| Divisibility tests | 12/12 | 100.00% |
| Greatest common divisor | 10/10 | 100.00% |
| Least common multiple | 9/9 | 100.00% |
| Multi-digit multiplication | 12/12 | 100.00% |
| Order of operations | 12/12 | 100.00% |
| Powers | 8/8 | 100.00% |
| Rounding natural numbers | 12/12 | 100.00% |
| Multi-digit subtraction | 12/12 | 100.00% |
| Percentages | 12/12 | 100.00% |
| Length unit conversion | 11/11 | 100.00% |
| Mass unit conversion | 10/11 | 90.91% |
| Time unit conversion | 10/10 | 100.00% |
| One-step word problems | 12/12 | 100.00% |
| Two-step word problems | 12/12 | 100.00% |

