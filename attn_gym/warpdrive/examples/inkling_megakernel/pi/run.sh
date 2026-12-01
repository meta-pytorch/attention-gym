#!/usr/bin/env bash
# The demo in one command: pi, with no skills, context files, prompt templates, themes or
# extensions but tok_s.ts (decode speed in the footer), on the Inkling server
# (python -m attn_gym.warpdrive.examples.inkling_megakernel.serve).
# Unless a server already listens on port 8765 (models.json), it starts one, through gpu-run when
# available, and stops it when pi exits. Run it from the directory pi should work in; arguments go
# to pi. The agent's shell gets the repo's .venv first on PATH, so its python has torch.
# The server merges a pi-adapted LoRA (serve.py --adapter), trained at reasoning effort high, so
# pi starts at --thinking high.
#
# pi's agent directory (sessions, settings) is INKLING_PI_HOME, outside the repo; models.json is
# copied there on every run. pi needs Node 22 or newer: the first such node among PI_NODE and
# PATH runs PI_BIN, else the first pi on PATH that is a Node script (a native pi build may come
# first on PATH).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../../../.." && pwd)"
port=8765
export PI_CODING_AGENT_DIR="${INKLING_PI_HOME:-${XDG_STATE_HOME:-$HOME/.local/state}/inkling-pi}"
mkdir -p "$PI_CODING_AGENT_DIR"
cp "$here/models.json" "$PI_CODING_AGENT_DIR/models.json"

mapfile -t nodes < <(type -ap node)
mapfile -t pis < <(type -ap pi)
node=""
for candidate in ${PI_NODE:+"$PI_NODE"} "${nodes[@]}"; do
  if "$candidate" -e 'process.exit(process.versions.node.split(".")[0] < 22 ? 1 : 0)' 2> /dev/null; then
    node="$candidate"
    break
  fi
done
pi="${PI_BIN:-}"
for candidate in "${pis[@]}"; do
  if [ -z "$pi" ] && [[ "$(head -c 32 "$candidate" | tr -d '\0')" == '#!'*node* ]]; then
    pi="$candidate"
  fi
done
if [ -z "$node" ]; then
  echo "pi needs Node >= 22; PATH has none: set PI_NODE to one" >&2
  exit 1
fi
if [ -z "$pi" ]; then
  echo "no npm pi (a Node script) on PATH: set PI_BIN to one" >&2
  exit 1
fi

if ! (exec 3<> /dev/tcp/127.0.0.1/$port) 2> /dev/null; then
  log="$PI_CODING_AGENT_DIR/serve.log"
  : > "$log"  # a previous run's address must not pass for this one's
  launch=()
  if command -v gpu-run > /dev/null; then
    launch=(gpu-run auto --)
  fi
  # Its own process group, so cleanup stops the launcher and the server, nothing else.
  (cd "$repo" && exec setsid "${launch[@]}" .venv/bin/python \
    -m attn_gym.warpdrive.examples.inkling_megakernel.serve --port $port) > "$log" 2>&1 &
  server=$!
  trap 'kill -- -$server 2> /dev/null || true; wait' EXIT
  echo "starting the Inkling server (log: $log)" >&2
  until grep -qF "http://127.0.0.1:$port/v1" "$log"; do  # printed once it listens
    if ! kill -0 $server 2> /dev/null; then
      tail "$log" >&2
      exit 1
    fi
    sleep 1
  done
fi
PATH="$repo/.venv/bin:$PATH" "$node" "$pi" --no-extensions -e "$here/tok_s.ts" --no-skills --no-context-files \
  --no-prompt-templates --no-themes --offline --model inkling/inkling-2-mini --thinking high "$@"
