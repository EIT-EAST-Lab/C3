#!/usr/bin/env bash
set -euo pipefail

# scripts/50_eval/paper_main_results.sh
#
# One evaluation-only run through openrlhf.cli.train_ppo_ray --eval_only. This is the
# evaluation step of the paper: scripts/70_rebuild/final_eval.py and
# scripts/70_rebuild/eval_probe.py call it once per group of suites and pass the decoding
# of that group in --extra_eval_args.
#
# Usage:
#   bash scripts/50_eval/paper_main_results.sh one \
#     --id <run_id> \
#     --profile greedy|n10 \
#     --method C3 \
#     --task math|code|configs/tasks/*.yaml \
#     --source_type train_run_dir|hf_base \
#     --train_run_dir ckpt/_runs/<run_id> \
#     --hf_base Qwen/Qwen3-4B-Instruct-2507 \
#     --seed 0 \
#     --out_subdir main_results
#
# Notes:
# - This script never trains. It runs openrlhf.cli.train_ppo_ray in --eval_only mode.
# - With --source_type hf_base, artifacts go to <ckpt_root>/_runs/_sft_main_results/<id>/...
# - With --source_type train_run_dir, artifacts go to <train_run_dir>/<out_subdir>/...

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source "${REPO_ROOT}/scripts/_lib/common_env.sh"
PYTHON_BIN="${PYTHON_BIN:-python}"

CKPT_ROOT="ckpt"
PROFILE=""
RUN_ID=""
RESUME="0"
VLLM_NUM_ENGINES="${VLLM_NUM_ENGINES:-1}"
VLLM_TP="${VLLM_TP:-1}"
VLLM_MEM_UTIL="${VLLM_MEM_UTIL:-0.85}"
PROMPT_MAX_LEN="${PROMPT_MAX_LEN:-2560}"
GENERATE_MAX_LEN="${GENERATE_MAX_LEN:-512}"
METHOD=""
TASK=""
SOURCE_TYPE=""
HF_BASE=""
TRAIN_RUN_DIR=""
SEED="0"
OUT_SUBDIR="main_results"
EXTRA_EVAL_ARGS=""
ALG_FOR_EVAL="auto"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/50_eval/paper_main_results.sh one [options]

Required:
  --id RUN_ID         Run ID, used in the output path
  --profile P         greedy (one sample at temperature 0) or n10 (ten at 0.7)
  --method M          Method label (e.g., C3, MAPPO, MAGRPO, SFT)
  --task T            math|code|path/to/task.yaml
  --source_type S     train_run_dir|hf_base
  --train_run_dir D   Training run to evaluate, with --source_type train_run_dir
  --hf_base ID|PATH   Model to evaluate, with --source_type hf_base

Optional:
  --ckpt_root DIR     Root of the hf_base output directories (default: ckpt)
  --seed N            Evaluation seed (default: 0)
  --out_subdir NAME   Output subdirectory (default: main_results)
  --extra_eval_args A Arguments appended to the trainer command; they override the profile
  --alg_for_eval A    Algorithm passed to the trainer (default: from the method label)
  --resume 0|1        Skip the evaluation if its artifacts exist (default: 0)

Environment:
  PYTHON_BIN              Python interpreter (default: python)
  VLLM_NUM_ENGINES        vLLM engines for eval-only (default: 1)
  VLLM_TP                 vLLM tensor parallel size (default: 1)
  VLLM_MEM_UTIL           vLLM memory util (default: 0.85)
  PROMPT_MAX_LEN          Prompt max len (default: 2560)
  GENERATE_MAX_LEN        Generation max len (default: 512)
  OPENRLHF_RAY_STOP_ON_EXIT
                          1 runs `ray stop --force` when the evaluation ends, which
                          stops every Ray job of the same user on the machine; set 0
                          when another one is running (default: 1)

EOF
}

_task_to_yaml() {
  local raw="${1:-}"
  local lower="${raw,,}"
  case "$lower" in
    math) echo "configs/tasks/math.yaml" ;;
    code) echo "configs/tasks/code.yaml" ;;
    *)
      if [[ "$raw" == /* ]]; then
        echo "$raw"
      elif [[ "$raw" == *.yaml ]]; then
        echo "${REPO_ROOT}/$raw"
      else
        echo "ERROR: unknown task: $raw (expected math|code|path/to/*.yaml)" >&2
        exit 2
      fi
      ;;
  esac
}

_eval_profile_params() {
  local profile="${1,,}"
  case "$profile" in
    greedy) echo "1|0" ;;
    n10)    echo "10|0.7" ;;
    *) echo "ERROR: unknown profile: $profile (expected greedy|n10)" >&2; exit 2 ;;
  esac
}

_sft_run_root() {
  local ckpt_root="$1" run_id="$2"
  local container="${ckpt_root}/_runs/_sft_main_results/${run_id}"
  mkdir -p "$container"
  echo "$container"
}

_detect_policy_source() {
  local run_root="$1"

  if [[ -d "$run_root/final_hf" ]]; then
    echo "shared|$run_root/final_hf|"
    return 0
  fi

  if ls "$run_root"/actor_* >/dev/null 2>&1; then
    echo "per_role||$run_root/actor_{role}"
    return 0
  fi

  echo "shared|$run_root|"
}

_is_sane_jsonl() {
  local p="$1"
  [[ -f "$p" ]] || return 1
  [[ -s "$p" ]] || return 1
  head -n 1 "$p" >/dev/null 2>&1 || return 1
  return 0
}

_infer_alg_from_method() {
  local m="${1,,}"
  # A method label may name a particular CHECKPOINT of a method rather than the run's final
  # model: `MAGRPO_S250` is MAGRPO's step-250 save, written out by
  # scripts/70_rebuild/export_tag_hf.py under its own method name so the supplementary row goes
  # through this same evaluation. The suffix belongs to the label, not to the algorithm, so it is
  # taken off before the dispatch and the evaluation runs with MAGRPO's own `--marl_algorithm`.
  # Without this the label fell through to "auto" and the same weights would have been evaluated
  # under a different algorithm setting than the label says.
  if [[ "$m" =~ ^(.+)_s[0-9]+$ ]]; then m="${BASH_REMATCH[1]}"; fi
  case "$m" in
    sft)   echo "none" ;;
    mappo) echo "mappo" ;;
    magrpo) echo "magrpo" ;;
    c3)    echo "c3" ;;
    *)     echo "auto" ;;
  esac
}

_run_eval_one() {
  local run_id="$1" method="$2" task="$3" profile="$4" seed="$5"
  local source_type="$6" source_val="$7" out_subdir="$8" extra_eval_args="$9" alg_for_eval="${10}"

  local task_yaml
  task_yaml="$(_task_to_yaml "$task")"
  [[ -f "$task_yaml" ]] || { echo "ERROR: task yaml not found: $task_yaml" >&2; exit 1; }

  local task_tag="$task"
  if [[ "$task_tag" == /* ]]; then
    task_tag="$(basename "$task_tag")"
  fi
  if [[ "$task_tag" == *.yaml ]]; then
    task_tag="${task_tag%.yaml}"
  fi
  task_tag="${task_tag,,}"

  local alg
  alg="$alg_for_eval"
  [[ -n "$alg" && "$alg" != "auto" ]] || alg="$(_infer_alg_from_method "$method")"

  local run_root
  local hf_pretrain=""
  if [[ "$source_type" == "hf_base" ]]; then
    run_root="$(_sft_run_root "$CKPT_ROOT" "$run_id")"
    hf_pretrain="$source_val"
  else
    run_root="$source_val"
  fi

  if [[ "$run_root" != /* ]]; then
    run_root="${REPO_ROOT}/${run_root}"
  fi

  if [[ -d "$run_root" && "$(basename "$run_root")" == "final_hf" ]]; then
    run_root="$(dirname "$run_root")"
  fi

  if [[ "$source_type" == "train_run_dir" ]] && [[ ! -d "$run_root" ]]; then
    echo "ERROR: train_run_dir not found: $run_root" >&2
    exit 1
  fi

  local eval_dir="${run_root%/}/${out_subdir}/${task_tag}/${profile}"
  local eval_jsonl="${eval_dir}/eval_only.jsonl"
  local eval_metrics="${eval_jsonl}.metrics.jsonl"
  mkdir -p "$eval_dir"

  if [[ "$RESUME" == "1" ]] && _is_sane_jsonl "$eval_jsonl" && _is_sane_jsonl "$eval_metrics"; then
    echo "[main_results] SKIP (resume): id=$run_id task=$task profile=$profile -> $eval_dir" >&2
    return 0
  fi

  rm -f "$eval_jsonl" "$eval_metrics" || true

  local mode pretrain pattern
  if [[ "$source_type" == "hf_base" ]]; then
    mode="shared"
    pretrain="$hf_pretrain"
    pattern=""
  else
    IFS='|' read -r mode pretrain pattern <<< "$(_detect_policy_source "$run_root")"
  fi

  local n_samples temp
  IFS='|' read -r n_samples temp <<< "$(_eval_profile_params "$profile")"
  local ray_tag
  ray_tag="$(printf '%s' "${run_id}_${task_tag}_${profile}" | sha1sum | cut -c1-10)"
  local ray_tmp_short="/tmp/c3r_${ray_tag}"

  echo "[main_results] RUN id=$run_id method=$method task=$task profile=$profile seed=$seed" >&2
  echo "[main_results]   run_root=$run_root" >&2
  echo "[main_results]   eval_dir=$eval_dir" >&2
  echo "[main_results]   policy_mode=$mode" >&2
  echo "[main_results]   alg_for_eval=$alg" >&2

  c3_repro_export_common_env "${REPO_ROOT}"
  export WANDB_DISABLED=true
  # Read by the trainer when it exits.
  export OPENRLHF_RAY_STOP_ON_EXIT="${OPENRLHF_RAY_STOP_ON_EXIT:-1}"

  local cmd=(
    "$PYTHON_BIN" -m openrlhf.cli.train_ppo_ray
    --c3_task "$task_yaml"
    --marl_algorithm "$alg"

    --eval_only
    --eval_global_step 0

    --seed "$seed"

    --actor_learning_rate 0
    --critic_learning_rate 0
    --max_norm 0

    --adam_betas 0.9 0.999
    --l2 0

    --init_kl_coef 0

    # NOTE: this is the evaluation entry point (the learning rates are set to 0 above, so no
    # optimization happens). The batch sizes below are conservative single-GPU generation defaults;
    # the training batch configuration is the recipe of scripts/40_train/paper_train.sh.
    --train_batch_size 1
    --micro_train_batch_size 1
    --rollout_batch_size 1
    --micro_rollout_batch_size 1

    --vllm_num_engines "$VLLM_NUM_ENGINES"
    --vllm_tensor_parallel_size "$VLLM_TP"
    --vllm_gpu_memory_utilization "$VLLM_MEM_UTIL"
    --enable_prefix_caching

    --prompt_max_len "$PROMPT_MAX_LEN"
    --generate_max_len "$GENERATE_MAX_LEN"

    --eval_steps 1
    --eval_n_samples_per_prompt "$n_samples"
    --eval_temperature "$temp"

    --eval_dump_path "$eval_jsonl"
    --eval_dump_mode overwrite
    --run_dir "${eval_dir}/driver_run"
    --log_dir "${eval_dir}/logs"
    --ray_tmpdir "${ray_tmp_short}"

    --use_wandb 0
  )

  if [[ "$mode" == "shared" ]]; then
    cmd+=(--policy_sharing_mode shared --pretrain "$pretrain")
  else
    cmd+=(--policy_sharing_mode per_role --pretrain_by_role_pattern "$pattern")
  fi

  if [[ -n "$extra_eval_args" ]]; then
    # shellcheck disable=SC2206
    extra=( $extra_eval_args )
    cmd+=("${extra[@]}")
  fi

  (
    cd "$REPO_ROOT"
    "${cmd[@]}"
  )

  if ! _is_sane_jsonl "$eval_jsonl" || ! _is_sane_jsonl "$eval_metrics"; then
    echo "ERROR: missing or invalid eval artifacts in $eval_dir" >&2
    exit 1
  fi
}

# -------------------------- command handler --------------------------

_do_one() {
  local name
  for name in RUN_ID PROFILE METHOD TASK SOURCE_TYPE; do
    [[ -n "${!name}" ]] || { echo "ERROR: --$( [[ "$name" == RUN_ID ]] && echo id || echo "${name,,}" ) is required" >&2; exit 2; }
  done

  local source_val=""
  case "$SOURCE_TYPE" in
    hf_base)
      [[ -n "$HF_BASE" ]] || { echo "ERROR: --hf_base required when --source_type=hf_base" >&2; exit 2; }
      source_val="$HF_BASE"
      ;;
    train_run_dir)
      [[ -n "$TRAIN_RUN_DIR" ]] || { echo "ERROR: --train_run_dir required when --source_type=train_run_dir" >&2; exit 2; }
      if [[ "$TRAIN_RUN_DIR" == /* ]]; then
        source_val="$TRAIN_RUN_DIR"
      else
        source_val="${REPO_ROOT}/${TRAIN_RUN_DIR}"
      fi
      ;;
    *)
      echo "ERROR: unknown --source_type: $SOURCE_TYPE (expected hf_base|train_run_dir)" >&2
      exit 2
      ;;
  esac

  _run_eval_one "$RUN_ID" "$METHOD" "$TASK" "$PROFILE" "$SEED" "$SOURCE_TYPE" "$source_val" \
    "$OUT_SUBDIR" "$EXTRA_EVAL_ARGS" "$ALG_FOR_EVAL"
}

CMD="${1:-}"
shift || true

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ckpt_root) CKPT_ROOT="${2:-}"; shift 2 ;;
    --profile) PROFILE="${2:-}"; shift 2 ;;
    --id) RUN_ID="${2:-}"; shift 2 ;;
    --resume) RESUME="${2:-0}"; shift 2 ;;
    --method) METHOD="${2:-}"; shift 2 ;;
    --task) TASK="${2:-}"; shift 2 ;;
    --source_type) SOURCE_TYPE="${2:-}"; shift 2 ;;
    --hf_base) HF_BASE="${2:-}"; shift 2 ;;
    --train_run_dir) TRAIN_RUN_DIR="${2:-}"; shift 2 ;;
    --seed) SEED="${2:-}"; shift 2 ;;
    --out_subdir) OUT_SUBDIR="${2:-}"; shift 2 ;;
    --extra_eval_args) EXTRA_EVAL_ARGS="${2:-}"; shift 2 ;;
    --alg_for_eval) ALG_FOR_EVAL="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

case "$CMD" in
  one) _do_one ;;
  -h|--help) usage; exit 0 ;;
  *) usage; exit 2 ;;
esac
