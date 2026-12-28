# Release Checklist

Use this checklist before publishing the repository or cutting a release snapshot.

## Repository surface

- `data/`, `artifacts/`, `results/`, `ckpt/`, `runs/`, `wandb/`, and `models/` are empty or absent.
- No private paths, ad hoc local scripts, or machine-specific configs have been introduced.
- No secrets, tokens, or cached credentials are present.

## Required local gate

Run the unified local gate on a CPU machine with the CPU tier installed. It needs
no GPU and no checkpoints:

```bash
bash scripts/90_audit/release_gate.sh
```

This gate currently runs:

1. `python -m pip check`
2. `pytest -q tests`, including `tests/contract/test_release_surface.py`
3. fixture-based math smoke, with the CPU-tier import checks
4. fixture-based code smoke
5. strict dataset manifest verification, when a prepared `data/` is present
6. the list of models to download (`download_models.sh --dry_run 1`)
7. `bash scripts/90_audit/pre_release.sh`, which includes the prose scan
8. a check that the gate itself left no artifacts in the working tree

Step 5 is skipped when `data/` is absent, which is the state of a clean checkout:
prepare the datasets first if you want the full gate.

Together, `pre_release.sh` and `release_gate.sh` verify:

- Absence of hard-coded private paths
- Absence of obvious leaked secrets
- Absence of bundled datasets or generated release-surface artifacts
- English prose with no em or en dashes, and no CJK outside the functional allowlist
- Bash scripting syntax sanity
- Python compilation and test suite sanity
- That the gate itself leaves no artifacts in the working tree

Both scripts run on a CPU machine with the CPU tier installed. The same two
stages run in CI on every push and pull request; see
[.github/workflows/ci-cpu.yml](../.github/workflows/ci-cpu.yml).

Run `tests/contract/test_release_surface.py` on its own when you only want the release
surface contracts:

```bash
pytest -q tests/contract/test_release_surface.py
```

## What is verified, and on what

<p>
  <a href="../.github/workflows/ci-cpu.yml"><img src="https://github.com/EIT-EAST-Lab/C3/actions/workflows/ci-cpu.yml/badge.svg" alt="CPU CI"></a>
  <a href="../.github/workflows/ci-cpu.yml"><img src="https://img.shields.io/github/check-runs/EIT-EAST-Lab/C3/main?nameFilter=release-audit&label=release%20audit" alt="Release audit"></a>
</p>

Every push runs the CPU tier on Python 3.11: install from `requirements/cpu.lock.txt`, a dependency
consistency check, the full unit suite, both fixture smoke tests, the prose scan, and the
pre-release audit. That is what the badges above report.

Two things the badges do not show:

- **The credit mechanism is checked without a GPU.** `tests/mechanism/` builds the paper's rollout
  tree by hand and compares the leave-one-out advantages against values computed by hand, so the
  arithmetic at the centre of the method can be confirmed in seconds.
- **The GPU tier is installed and imported, not trained end to end, in CI.** No hosted runner has
  the hardware. `requirements/gpu.lock.txt` records the training runs it was checked with, and
  `requirements/gpu-paper.lock.txt` pins the environment that produced the published numbers.

## Extended paper-facing checks

These are recommended before a public paper artifact release:

1. Strict data verification:

```bash
bash scripts/10_data/prepare_all.sh --out_dir data --strict 1
```

2. The command lines of the training recipes, and of the final evaluation,
printed without starting anything:

```bash
for R in $(python -m c3.utils.paper_train_contract recipes); do
  DRY_RUN=1 RECIPE=$R PRETRAIN=Qwen/Qwen3-4B-Instruct-2507 bash scripts/40_train/paper_train.sh
done
python scripts/70_rebuild/final_eval.py --policy Qwen/Qwen3-4B-Instruct-2507 --dry-run
```

3. Optional release gate with a real HF base model:

```bash
HF_BASE='Qwen/Qwen3-4B-Instruct-2507' RUN_SFT_EVAL=1 bash scripts/90_audit/release_gate.sh
```

## Packaging

- `pyproject.toml` carries the release version, and `CHANGELOG.md` has an entry
  for it.
- `requirements/cpu.lock.txt` was regenerated from a fresh virtual environment,
  and its header states when and how.
- `requirements/gpu.lock.txt` was regenerated, and its header says what was
  checked and on what machine. A re-freeze is checked by training with it: C3 and
  MAPPO, as in "A first run" of `docs/00_getting_started.md`. Importing the
  training code is not enough, since the critic is only built when a run starts.
- `requirements/gpu-paper.lock.txt` is untouched. It is a historical record.

## Documentation

- `README.md` matches the current release policy and entrypoints.
- `docs/00_getting_started.md` matches actual installation and smoke commands.
- `docs/10_code_map.md` and `docs/20_implementation_audit.md` still match the primary implementation path.
- `docs/30_data_sources.md` and `configs/data_manifest.yaml` remain consistent.
- Every relative documentation link resolves. `tests/contract/test_release_surface.py`
  checks this, so a moved file cannot slip through.

## Governance and metadata

- `LICENSE`, `CITATION.cff`, and `THIRD_PARTY_NOTICES.md` are up to date.
- `.github/workflows/ci-cpu.yml` still matches the intended release gate, and its
  two jobs are green on the release commit.
- Community files (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`) still describe the current workflow.
