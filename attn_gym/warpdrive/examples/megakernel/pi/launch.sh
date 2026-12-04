#!/usr/bin/env bash
# Pi on a megakernel family's server, for the family pi/run.sh wrappers. Arguments: the family's
# pi/ directory, its server port, Pi model, initial thinking level and gpu-run GPU (empty for a
# direct launch), then Pi's own; PI_CODING_AGENT_DIR must be exported (Pi's sessions and
# settings; models.json is copied there on every run).
# Unless a server already listens on the port, starts one and stops it when Pi exits.
# Pi runs in the caller's working directory with no skills, context files, prompt templates,
# themes or extensions but tok_s.ts (decode speed in the footer); its shell gets the repo's .venv
# first on PATH. Pi is PI_BIN, else the first runnable pi on PATH: a native build runs as is, the
# npm build under the first Node 22+ among PI_NODE and PATH.
set -euo pipefail
here=$1 port=$2 model=$3 thinking=$4 gpu=$5
shift 5
repo="$(cd "$here/../../../../.." && pwd)"
family="$(basename "$(dirname "$here")")"
mkdir -p "$PI_CODING_AGENT_DIR"
cp "$here/models.json" "$PI_CODING_AGENT_DIR/models.json"

mapfile -t nodes < <(type -ap node)
node=""
for candidate in ${PI_NODE:+"$PI_NODE"} "${nodes[@]}"; do
  if "$candidate" -e 'process.exit(process.versions.node.split(".")[0] < 22 ? 1 : 0)' 2> /dev/null; then
    node="$candidate"
    break
  fi
done
mapfile -t pis < <(if [ -n "${PI_BIN:-}" ]; then printf '%s\n' "$PI_BIN"; else type -ap pi; fi)
launch_pi=()
skipped=""
for candidate in "${pis[@]}"; do
  shebang=""
  IFS= read -r shebang < "$candidate" 2> /dev/null || true
  if [[ "$shebang" != '#!'*node* ]]; then
    launch_pi=("$candidate")  # a native build
  elif [ -n "$node" ]; then
    launch_pi=("$node" "$candidate")  # the npm build
  else
    skipped="$candidate"
    continue
  fi
  break
done
if [ ${#launch_pi[@]} -eq 0 ]; then
  if [ -n "$skipped" ]; then
    echo "$skipped needs Node >= 22: set PI_NODE to one (or PI_BIN to another pi)" >&2
  else
    echo "no pi on PATH: install Pi at Meta or the npm pi, or set PI_BIN" >&2
  fi
  exit 1
fi

if ! (exec 3<> "/dev/tcp/127.0.0.1/$port") 2> /dev/null; then
  log="$PI_CODING_AGENT_DIR/serve.log"
  : > "$log"  # a previous run's address must not pass for this one's
  launch=()
  if [[ -n "$gpu" ]]; then
    launch=(gpu-run "$gpu" --)
  fi
  # Its own process group, so cleanup stops the launcher and the server, nothing else.
  (cd "$repo" && exec setsid "${launch[@]}" .venv/bin/python \
    -m "attn_gym.warpdrive.examples.$family.serve" --port "$port") > "$log" 2>&1 &
  server=$!
  trap 'kill -- -$server 2> /dev/null || true; wait' EXIT
  echo "starting the $model server (log: $log)" >&2
  until grep -qF "http://127.0.0.1:$port/v1" "$log"; do  # printed once it listens
    if ! kill -0 $server 2> /dev/null; then
      tail "$log" >&2
      exit 1
    fi
    sleep 1
  done
fi
extension="$(dirname "${BASH_SOURCE[0]}")/tok_s.ts"
PATH="$repo/.venv/bin:$PATH" "${launch_pi[@]}" --no-extensions -e "$extension" --no-skills --no-context-files \
  --no-prompt-templates --no-themes --offline --model "$model" --thinking "$thinking" "$@"
