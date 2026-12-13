# UCU AI Homework 4 — Ukrainian math word problems

The [final notebook](release/final_notebook/homework4.ipynb) runs the two Gemma 3 4B IT adapters and evaluates the fraction policies. The [published report](https://scorpion1355.github.io/AI_HW4/) summarizes the experiments. The final pipeline scored **303/306 (99.02%)** on the fixed local validation split.

## Published adapters

| Adapter | Hugging Face revision | Validation with the final calculator and reasoning fallback |
|---|---|---:|
| [Candidate B](https://huggingface.co/Scorpion1355/gemma-3-4b-ukrainian-math-b) | [`8dd2482`](https://huggingface.co/Scorpion1355/gemma-3-4b-ukrainian-math-b/tree/8dd248293758a703cb14f51c89292898df43e01e) | 297/306 |
| [B-distill](https://huggingface.co/Scorpion1355/gemma-3-4b-ukrainian-math-distill) | [`cc2ca1d`](https://huggingface.co/Scorpion1355/gemma-3-4b-ukrainian-math-distill/tree/cc2ca1d480e2cde76f2d4276ef569422b3ba60db) | 300/306 |

Download `adapter_config.json` and `adapter_model.safetensors` from each revision into `inputs/adapters/b/` and `inputs/adapters/distill/`, respectively. Follow the notebook setup for the licensed Gemma base and course files. Start with `HW4_MODE=smoke`, then use `validation` for the fixed split. Section 9 also needs the baseline results described in Section 4.

## Bonus experiments and reproduction

Each experiment used the same 306 validation problems. Compare scores within each experiment because the prompts and calculator settings changed between runs.

### 1. Qwen3-to-Gemma distillation

[Notebook Section 5](release/final_notebook/homework4.ipynb) uses Qwen3-4B-Instruct-2507 to propose calculator programs for the 1,102 fit problems. The verifier executes each proposal and checks its normalized answer against the training label. Of 952 verified programs, 488 entered the training mix alongside 488 supplied solutions and 126 answer-only targets. Gemma trained for 69 updates, then continued for 64 updates on real problems to produce Candidate B.

Section 6 covers a separate correction round. B-distill continued from B using verified programs and extra copies of corrections for earlier mistakes. Under the same final inference settings, this round fixed four answers and broke one, moving from 297 to 300 correct. That comparison measures the correction round alone.

### 2. Group Relative Policy Optimization (GRPO)

The [reasoning pilot](experiments/grpo_reasoning_v1/pilot.py) sampled four completions per fit problem from Candidate B and rewarded exact answers. Only 30 of 128 groups contained both correct and incorrect completions. Those groups provided a learning signal in 19 of 32 batches. The other 13 batches produced no optimizer update.

With the same greedy reasoning prompt and answer extractor before and after training, accuracy fell from **210/306 to 207/306**. The pilot fixed zero answers and broke three. The final pipeline retained the original adapter.

### 3. Verified synthetic training problems

The [problem generator](src/hw4/syn_families.py) computed answers in two ways and checked the corresponding expressions. [Qwen generated Ukrainian wording](src/hw4/syn_generate.py) and solved each candidate without seeing the label. Both the calculator and reasoning answers had to match. [Pool assembly](src/hw4/syn_assemble.py) filtered duplicates and near matches.

The [matched training runs](src/hw4/syn_train.py) started from the same checkpoint and used 64 updates each. The control used 1,024 real examples. The treatment replaced 256 with verified synthetic problems while preserving the mix of prompt types. Under the earlier 96-token calculator setting, both scored **279/306**. The [paired comparison](src/hw4/syn_compare.py) found five fixes and five regressions. Candidate B uses the real-only control.

## Files and fixed-weight reproduction

- [Standalone notebook](release/final_notebook/homework4.ipynb)
- [Report PDF](output/pdf/report.pdf)
- [Report on the main branch](https://github.com/Scorpion1355/AI_HW4/blob/main/report.md)
- [Tested package versions](release/candidate_b_requirements.txt)

The notebook is self-contained; its first configuration cell documents the modes and paths. Provide authorized course `train.csv`, `test.csv`, and `sample_submission.csv` under `inputs/`, or configure their paths in the notebook. Obtain the gated official `google/gemma-3-4b-it` base at revision `093f9f388b31de276ce2de164bdc2081324b9767`, and make both adapters above available at their exact revisions. The user must independently obtain any required model access and accept applicable terms. The tested environment uses Python 3.12.8, CUDA 11.8, BF16/NF4, and an 8 GiB RTX 3070 Ti laptop GPU; install the matching PyTorch wheel and the versions in the linked requirements file, plus scikit-learn 1.7.2 and Jupyter.

Open the notebook in a fresh directory, set `HW4_ADAPTER_B` and `HW4_ADAPTER_DISTILL` or edit the configuration cell, and use **Run All**. `HW4_MODE=smoke`, `inner_dev`, and `validation` do not require test inputs. `HW4_MODE=full` creates both submission variants in a private, fingerprinted work directory. Offline mode requires all model files in local paths or the user's authorized cache. Outputs, course data and per-row records should remain private.

## Scope of the bonus source files

The notebook embeds the main training and final inference implementation. The supplementary `src/hw4/` and `experiments/grpo_reasoning_v1/` files retain the historical experiment logic for inspection. They do not include course data, model weights, split manifests, teacher outputs, optimizer states or row-level records. Those prerequisites must be regenerated from authorized inputs or supplied privately; copying these source files alone does not reproduce historical numerical results.

- **Teacher distillation:** `hw4.campaign_teacher` and `hw4.campaign_train` require the reconstructed split, authorized training CSV, pinned Qwen teacher and Gemma base, plus generated fit-only teacher records. The notebook provides the end-to-end training path; execute it only when the required models, disk space and time are available.
- **GRPO reasoning:** `experiments/grpo_reasoning_v1/pilot.py` is the historical pilot, with its original absolute date window and strict starting adapter/directory hash. It requires the exact original adapter directory, reconstructed split, authorized training data and compatible local environment. Its recorded window has expired; replaying it requires a separately reviewed update to scheduling and paths. The original saved rollouts, optimizer state and per-ID evaluations are not published here. The reported 210/306 to 207/306 comparison was measured by that earlier run, not by this repository checkout.
- **Synthetic treatment:** `hw4.syn_generate`, `hw4.syn_assemble`, `hw4.syn_train`, and `hw4.syn_compare` require authorized model snapshots, the original split and regenerated fit-only supervision, a verified synthetic pool, and the mixed parent adapter. These historical commands use development-relative paths under `data/`, `artifacts/`, and `runs/`; those paths must be reconstructed privately before running. `python -m hw4.syn_generate --help`, `python -m hw4.syn_assemble --help`, `python -m hw4.syn_train --help`, and `python -m hw4.syn_compare --help` show their parameters. No synthetic pool or teacher-generated examples are included.

The shared canonicalizer and bounded calculator are in `src/hw4/answers.py` and `src/hw4/expression.py`. The normalized-duplicate split implementation is `src/hw4/split_v2.py`. Exact numerical reproduction can vary with GPU and software; the fixed-weight validation and saved-result comparisons are reported in the notebook rather than assumed from a model or CSV hash.
