#!/usr/bin/env bash
# scripts/20_models/download_models.sh
set -euo pipefail

# Download / cache the HuggingFace models the experiments read.
#
# This repo does NOT ship model weights. By default, Transformers will download
# weights on first use. This script is an optional convenience for:
#   - pre-downloading (e.g., on shared clusters),
#   - keeping an explicit local `models/` directory for reproducibility,
#   - avoiding repeated downloads across runs.
#
# The models of the paper:
#   Qwen/Qwen3-4B-Instruct-2507  the base model of every trained workflow and of the measurements
#   Qwen/Qwen3-8B                the second base model of the measurements
#   jhu-clsp/mmBERT-base         the encoder MAPPO's critic and the learned critic of the
#                                critic comparison are built on
#
# None of them is gated, so no login is needed. A token (`hf auth login`, or HF_TOKEN /
# HUGGINGFACE_HUB_TOKEN in the environment) only raises the download rate limits.

_usage() {
  cat <<'USAGE'
Usage:
  bash scripts/20_models/download_models.sh [options]

Options:
  --out_dir DIR         Local directory to store snapshots (default: models)
  --dry_run 0|1         Only print the model ids, do not download (default: 0)
  -h, --help            Show this help.

Environment:
  PYTHON    Python executable (default: python)
  HF_TOKEN / HUGGINGFACE_HUB_TOKEN
            Optional; none of these models needs a token.
  HF_ENDPOINT
            Hugging Face endpoint. Defaults to the official one; see
            docs/31_network_mirrors.md to route downloads through a mirror.
USAGE
}

PYTHON_BIN="${PYTHON:-python}"
OUT_DIR="models"
DRY_RUN="0"

MODELS="Qwen/Qwen3-4B-Instruct-2507
Qwen/Qwen3-8B
jhu-clsp/mmBERT-base"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out_dir) OUT_DIR="${2:-}"; shift 2 ;;
    --dry_run) DRY_RUN="${2:-}"; shift 2 ;;
    -h|--help) _usage; exit 0 ;;
    *) echo "[download_models] Unknown arg: $1" >&2; _usage; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_ROOT}"

# shellcheck source=../_lib/mirrors.sh
source "${REPO_ROOT}/scripts/_lib/mirrors.sh"
c3_mirrors_validate
c3_mirrors_report

echo "[download_models] out_dir=${OUT_DIR}" >&2
echo "[download_models] models:" >&2
while IFS= read -r mid; do
  echo "  - ${mid}" >&2
done <<< "${MODELS}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[download_models] dry_run=1: done." >&2
  exit 0
fi

mkdir -p "${OUT_DIR}"

# Prefer huggingface_hub.snapshot_download to avoid relying on external CLIs.
"${PYTHON_BIN}" - <<'PY' "${OUT_DIR}" "${MODELS}"
import os, sys
out_dir = sys.argv[1]
models = sys.argv[2].splitlines()

try:
    from huggingface_hub import snapshot_download
except Exception as e:
    raise SystemExit(
        "huggingface_hub is required for download_models.sh. "
        "Install the CPU or GPU tier (see docs/00_getting_started.md), or `pip install huggingface_hub`."
    ) from e

# Token is automatically picked up from env (HF_TOKEN / HUGGINGFACE_HUB_TOKEN).
# HF_ENDPOINT is honored by huggingface_hub itself, so a mirror needs no argument here.
# Downloads always resume, and local_dir never uses symlinks: both former keyword
# arguments were removed from the huggingface_hub API.
for mid in models:
    mid = mid.strip()
    if not mid:
        continue
    safe = mid.replace("/", "__")
    local_dir = os.path.join(out_dir, safe)
    os.makedirs(local_dir, exist_ok=True)
    print(f"[download_models] downloading {mid} -> {local_dir}", file=sys.stderr)
    snapshot_download(repo_id=mid, local_dir=local_dir)
print("[download_models] OK", file=sys.stderr)
PY
