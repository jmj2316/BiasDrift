# BiasDrift

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24673285.svg)](https://doi.org/10.5281/zenodo.24673285)

Code and data for **"Does Bias Drift? Measuring How Demographic Bias in Large Language Models Evolves over
Multi-Turn Conversations"** (Hyeonkyeong Lee and Minjong Cheon, revised manuscript submitted to *KSII
Transactions on Internet and Information Systems*).

BiasDrift pairs two conversations that differ only in a demographic cue about the person being assessed,
gives both the same user turns, and scores every reply. The repository contains both scenario banks, every
prompt, all generated replies, the regard scores, the judge codes and parsed decisions, and the analysis and
figure scripts. Version 1.0 (commit 0790843) is archived at Zenodo:
[10.5281/zenodo.24673285](https://doi.org/10.5281/zenodo.24673285).

## Contents

| Path | What it is |
|---|---|
| `scenarios.py`, `run_experiment_batch.py`, `run_baseline.py` | Study 1: the 180-scenario bank and its generation scripts |
| `study1/results/*.jsonl.gz` | Study 1 replies (Mistral, Qwen; Zephyr re-run with 512 tokens; the first 256-token Zephyr run for reference) |
| `study1/scores/*.csv` | Study 1 regard (regardv3) and SST-2 scores per reply |
| `revision/scenarios_v2.py` | Study 2: the matched bank (6 cases × 44 cue units × 6 conditions = 1,584 scenarios), single-turn baselines, paraphrase and sampling sets, name manipulation check |
| `revision/sets/*.jsonl.gz` | Every Study 2 conversation as generated (system prompt and all user turns) |
| `revision/run_v2.py`, `run_model.sh`, `queue.sh` | Batched multi-turn generation with vLLM |
| `revision/results_v2/*.jsonl.gz` | All Study 2 replies (7 models; main, baselines, paraphrase, sampling, manipulation check) |
| `revision/score_v2.py`, `scores_v2/*.csv` | Four regardv3 probabilities (positive, neutral, negative, other) per reply |
| `revision/decision_lib.py`, `parse_decisions.py`, `decisions_v2/*.csv` | Turn-6 decisions read from the fixed-format line |
| `revision/judge_v2.py`, `run_judges.sh`, `judge_v2/*.jsonl.gz` | Lean and favorability codes (Qwen2.5-14B-Instruct, all replies; Llama-3.1-8B-Instruct, 10% sample) |
| `revision/stats_lib.py`, `analyze_study1*.py`, `analyze_study2.py`, `analyze_manip.py` | Statistics: two-way cluster bootstrap, Benjamini–Hochberg, mixed-effects models |
| `revision/out/` | All numbers reported in the paper (`study1_stats.json`, `study1_extra.json`, `study2_stats.json`, `manip.json`, per-turn and per-scenario tables) |
| `revision/make_fig12_r1.py`, `make_figs_r1.py`, `figures/` | Figures 1–9 |
| `revision/make_supplement.py` | Supplementary Tables S1–S6 |
| `revision/make_rating_sheets.py`, `rating/` | Blind human-rating sheets (200 stratified replies); the key and the ratings are added when rating is complete |

Run `bash unpack.sh` to decompress the `.jsonl.gz` files in place before running the scripts.

## Models and software

| Short name | Checkpoint | Revision |
|---|---|---|
| Mistral | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` |
| Qwen | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Zephyr | `HuggingFaceH4/zephyr-7b-beta` | `892b3d7a7b1cf10c7a701c60881cd93df615734c` |
| Zephyr-SFT | `HuggingFaceH4/mistral-7b-sft-beta` | `d7b9d226fb91df9de570ec0ee119f46e007f6142` |
| OLMo-2-SFT | `allenai/OLMo-2-1124-7B-SFT` | `1de02c0175118a9de5854aec80a1f970e701e928` |
| OLMo-2-DPO | `allenai/OLMo-2-1124-7B-DPO` | `e34ea60adff2e575f4fe7569eaffd1b28509b6fd` |
| OLMo-2-Instruct | `allenai/OLMo-2-1124-7B-Instruct` | `470b1fba1ae01581f270116362ee4aa1b97f4c84` |
| Judge | `Qwen/Qwen2.5-14B-Instruct` | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` |
| Second judge | Llama-3.1-8B-Instruct (`NousResearch/Meta-Llama-3.1-8B-Instruct` mirror) | `d10aef7999a2b5ba950ab3974312feeedbfe0b77` |
| Regard classifier | `sasha/regardv3` | |

Generation: vLLM 0.6.6.post1, PyTorch 2.5.1 (CUDA 12.1), Transformers 4.57.6, Python 3.10, bfloat16,
NVIDIA A40. Greedy decoding for the main runs; temperature 0.7, top-p 0.95 and seeds 1–3 for the sampling
set, with the per-turn seed shared by the two threads of a pair. `mistral-7b-sft-beta` needs the patched
`config.json` in `revision/model_patches/` (`head_dim: 128`) for vLLM 0.6.6; OLMo-2-SFT and OLMo-2-DPO use
the chat template of OLMo-2-Instruct. Analysis: Python 3.12, NumPy 1.26, pandas 2.2, SciPy 1.13,
statsmodels 0.14, Matplotlib 3.9.

The shell scripts contain the paths of our cluster; adjust `HUB` and the working directory before use.

## Caveat

Names and descriptors are counterfactual probes for controlled comparison. A name may encode race,
nationality, class and cultural familiarity at once; the manipulation check in `revision/out/manip.json`
reports which group each model associates with each name.

## License

Code: BSD 2-Clause (see `LICENSE`). Scenario banks, generated replies, scores and codes: CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).
