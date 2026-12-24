# Third-Party Notices

This repository (C3) is built on top of, and interoperates with, third-party open-source software and public datasets.
This document summarizes major attributions. It is **not** a substitute for the full license texts of those projects.

> **Important:** This repository does **not** redistribute third-party datasets.
> Dataset files are downloaded by scripts under `scripts/10_data/` from their official sources and prepared into canonical JSONL artifacts.

For the **single source of truth** on dataset IDs, pinned revisions, prepared artifact paths, and SHA256 checksums, see:

- `configs/data_manifest.yaml`
- `docs/30_data_sources.md`

---

## Upstream base: OpenRLHF

- Project: OpenRLHF (OpenRLHF/OpenRLHF)
- License: Apache License 2.0
- Notes: We preserve `openrlhf/` for traceability and compatibility. See `docs/40_upstream.md`.

---

## Math answer checking and role prompts: MARFT

- Project: MARFT, Multi-Agent Reinforcement Fine-Tuning ([jwliao-ai/MARFT](https://github.com/jwliao-ai/MARFT); Liao et al., 2025)
- License: Apache License 2.0
- Used in:
  - `c3/envs/math/backends/marft/verify_utils.py`, answer normalization and equality. The MARFT file builds on the answer checker of PRM800K ([openai/prm800k](https://github.com/openai/prm800k), MIT) and on the MATH release ([hendrycks/math](https://github.com/hendrycks/math), MIT).
  - `c3/envs/math/backends/marft/math_verify.py`. The MARFT file carries "Copyright 2024 Bytedance Ltd. and/or its affiliates", Apache License 2.0.
  - `configs/roles/math/`: the Reasoner, Actor and Verifier prompts are adapted from MARFT's math profiles.
- Notes: Both Python files are modified; each states its origin and what was changed at the top.

---

## Major software dependencies (non-exhaustive)

C3 relies on the standard LLM training ecosystem, including (but not limited to):

- Ray (distributed execution)
- vLLM (fast inference engine)
- DeepSpeed (distributed training)
- PyTorch (core ML framework)
- Hugging Face Transformers / Datasets / Hub tooling

Each dependency is governed by its own license; please refer to their upstream repositories and license files.

---

## Datasets used by the paper configs (downloaded; no redistribution)

Below items are summarized **exactly as pinned in `configs/data_manifest.yaml`** (dataset IDs / splits / outputs).
The manifest also includes pinned upstream revisions and prepared-artifact SHA256 values for reproducibility.

### MATH (train) + MATH500

- Academic origin: Hendrycks et al., “Measuring Mathematical Problem Solving With the MATH Dataset”
- Upstream HF IDs (pinned in manifest):
  - `EleutherAI/hendrycks_math` (used for the **train** and **test** artifacts in this release; upstream stores one config per subject, and each artifact is the union of the seven subject configs, see manifest notes)
  - `HuggingFaceH4/MATH-500` (benchmark)
- Prepared outputs (via `scripts/10_data/prepare_math.py`):
  - `data/MATH/train.jsonl`
  - `data/MATH/test_full.jsonl`
  - `data/MATH/pool_informative.jsonl` (a subset of `data/MATH/test_full.jsonl`, selected by the id list in `configs/data/pool_informative_ids.json`)
  - `data/MATH500/test.jsonl`
- License: MIT for `EleutherAI/hendrycks_math`; the card of `HuggingFaceH4/MATH-500`, a subset of the same problems, states none.

### GSM8K

- Academic origin: Cobbe et al., “Training Verifiers to Solve Math Word Problems”
- Upstream HF ID (pinned in manifest): `openai/gsm8k` (`config: main`)
- Prepared output:
  - `data/GSM8K/test.jsonl`
- License: MIT.

### CMATH (train/test)

- Academic origin: CMATH benchmark (see upstream dataset card for citation details)
- Upstream HF ID (pinned in manifest): `weitianwen/cmath`
- Prepared outputs (via `scripts/10_data/prepare_math.py`):
  - `data/CMATH/train.jsonl` (**from upstream `validation` split**, per manifest pin/notes)
  - `data/CMATH/test.jsonl`
- License: CC BY 4.0.

### MBPP + MBPP+ (EvalPlus)

- Academic origin: MBPP benchmark (see upstream dataset card for citation details)
- Upstream HF ID (pinned in manifest): `google-research-datasets/mbpp` (`config: full`)
- MBPP prepared outputs (via `scripts/10_data/prepare_code.py`):
  - `data/MBPP/train.jsonl`
  - `data/MBPP/test.jsonl`
  - `data/MBPP/pool_informative.jsonl` (a subset of `data/MBPP/test.jsonl`, selected by the id list in `configs/data/pool_code_ids.json`)

- MBPP+ (stronger tests) is prepared from EvalPlus:
  - Manifest entry name: `MBPP+`
  - Manifest source kind: `evalplus`
  - Manifest pinned provenance tag: `evalplus@0.3.1`
  - Prepared output (via `scripts/10_data/prepare_code.py`):
    - `data/MBPP_PLUS/test.jsonl`
- License: CC BY 4.0 for MBPP; Apache License 2.0 for EvalPlus ([evalplus/evalplus](https://github.com/evalplus/evalplus)).

> Note on MBPP+ reproducibility:
> - This release pins MBPP+ to an explicit EvalPlus version tag in the manifest.
> - Strict verification (`--strict 1`) enforces that your environment matches the pinned provenance rule.
> - An EvalPlus task holds `prompt`, `canonical_solution`, `assertion`, `contract`,
>   `entry_point`, `atol`, `base_input`, `plus_input` and `task_id`. The prepared row
>   carries the statement, the reference solution and every input, and computes the
>   expected value by running the reference while the test runs, so no EvalPlus output
>   is redistributed and the comparison is EvalPlus's own.
> - There is no fallback source. See `docs/30_data_sources.md`.

### HotpotQA

- Academic origin: Yang et al., “HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering”
- Upstream HF ID (pinned in manifest): `hotpotqa/hotpot_qa` (`config: distractor`, its `validation` split)
- Prepared outputs (via `scripts/10_data/prepare_search.py`):
  - `data/HOTPOT/dev.jsonl`
  - `data/HOTPOT/library.jsonl` (the context paragraphs of those questions, from Wikipedia)
  - `data/HOTPOT/pool_informative.jsonl` (a subset of `data/HOTPOT/dev.jsonl`, selected by the id list in `configs/data/pool_search_ids.json`)
- License: CC BY-SA 4.0 for the data; Apache License 2.0 for the evaluation script [hotpot_evaluate_v1.py](https://github.com/hotpotqa/hotpot), whose answer normalization and exact match `c3/envs/search/reward.py` carries.

### Minerva-Math

- Benchmark: Minerva Math, the OCWCourses problem set released with the Minerva paper (see upstream dataset card for citation details)
- Upstream HF ID (pinned in manifest): `math-ai/minervamath`
- Prepared output (via `scripts/10_data/prepare_math.py`):
  - `data/MINERVA_MATH/test.jsonl`
- License: the dataset card states none.

### OlympiadBench

- Benchmark: OlympiadBench, the open-ended text-only English maths subset (see upstream dataset card for citation details)
- Upstream HF ID (pinned in manifest): `math-ai/olympiadbench`
- Prepared output (via `scripts/10_data/prepare_math.py`):
  - `data/OLYMPIADBENCH/test.jsonl`
- License: the dataset card states none.

### AMC23

- Benchmark: the short-answer problems of AMC 2023 (see upstream dataset card for citation details)
- Upstream HF ID (pinned in manifest): `math-ai/amc23`
- Prepared output (via `scripts/10_data/prepare_math.py`):
  - `data/AMC23/test.jsonl`
- License: the dataset card states none.

### AIME24

- Benchmark: the problems of AIME 2024 (see upstream dataset card for citation details)
- Upstream HF ID (pinned in manifest): `math-ai/aime24`
- Prepared output (via `scripts/10_data/prepare_math.py`):
  - `data/AIME24/test.jsonl`
- License: Apache License 2.0.

### AIME25

- Benchmark: the problems of AIME 2025 (see upstream dataset card for citation details)
- Upstream HF ID (pinned in manifest): `math-ai/aime25`
- Prepared output (via `scripts/10_data/prepare_math.py`):
  - `data/AIME25/test.jsonl`
- License: Apache License 2.0.

> Note on the five entries above: they are evaluation only and nothing trains on
> them. `scripts/10_data/prepare_math.py` prepares them by default
> (`--prepare_candidate_benchmarks`, which defaults to `1`).

---

## Acknowledgements

If you believe an attribution is missing or incorrect, please open an issue or PR with:
- the upstream project/dataset,
- a pointer to its license / dataset card,
- and where it is used in this repository.
