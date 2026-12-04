#!/usr/bin/env bash
# Run pi in the current directory on Inkling's pi-adapted LoRA (serve.py --adapter), trained at
# high reasoning effort, so pi starts at --thinking high. Arguments go to pi. Set INKLING_PI_HOME
# for another agent directory; ../../megakernel/pi/launch.sh documents the rest.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PI_CODING_AGENT_DIR="${INKLING_PI_HOME:-${XDG_STATE_HOME:-$HOME/.local/state}/inkling-pi}"
gpu=""
if command -v gpu-run > /dev/null; then gpu=auto; fi
exec "$here/../../megakernel/pi/launch.sh" "$here" 8765 inkling/inkling-2-mini high "$gpu" "$@"
