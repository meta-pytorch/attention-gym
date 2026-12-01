#!/usr/bin/env bash
# pi with no extensions, skills, context files, prompt templates or themes, on the Inkling server
# (python -m attn_gym.warpdrive.examples.inkling_megakernel.serve, port 8765 in models.json).
# Its agent directory (sessions, settings) is INKLING_PI_HOME, outside the repo; models.json is
# copied there on every run. Arguments go to pi. pi needs Node 22 or newer: PI_NODE names one
# when the node on PATH is older.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PI_CODING_AGENT_DIR="${INKLING_PI_HOME:-${XDG_STATE_HOME:-$HOME/.local/state}/inkling-pi}"
mkdir -p "$PI_CODING_AGENT_DIR"
cp "$here/models.json" "$PI_CODING_AGENT_DIR/models.json"
node="${PI_NODE:-node}"
if [ "$("$node" -p 'process.versions.node.split(".")[0]')" -lt 22 ]; then
  echo "pi needs Node >= 22; $node is $("$node" --version). Set PI_NODE." >&2
  exit 1
fi
exec "$node" "$(command -v pi)" --no-extensions --no-skills --no-context-files \
  --no-prompt-templates --no-themes --offline --model inkling/inkling-2-mini --thinking low "$@"
