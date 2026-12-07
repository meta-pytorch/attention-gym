#!/usr/bin/env bash
# Run pi in the current directory on the Qwen4 megakernel. Arguments go to pi.
# The server runs under gpu-run when it is installed (any free GPU, or QWEN4_GPU), else directly.
# Set QWEN4_PI_HOME for another agent directory;
# ../../megakernel/pi/launch.sh documents the rest.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PI_CODING_AGENT_DIR="${QWEN4_PI_HOME:-${XDG_STATE_HOME:-$HOME/.local/state}/qwen4-pi}"
gpu="${QWEN4_GPU:-}"
if [[ -z "$gpu" ]] && command -v gpu-run > /dev/null; then gpu=auto; fi
exec "$here/../../megakernel/pi/launch.sh" "$here" 8766 qwen4/qwen4-35b-a3b off "$gpu" "$@"
