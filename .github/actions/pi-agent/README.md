# pi Agent (Bedrock)

Runs one hermetic, non-interactive [pi](https://github.com/earendil-works/pi) session
against Amazon Bedrock: an alternative to `anthropics/claude-code-action` with a choice of
models (Claude and OpenAI on Bedrock) and our own TypeScript extensions. This self-contained action
is vendored from [PyTorch's action at dc515b2](https://github.com/pytorch/pytorch/tree/dc515b271c32e2e143af67e148473f42ed225a8e/.github/actions/pi-agent)
under its [BSD-3-Clause license](LICENSE). Attention Gym owns its model configuration and updates;
the npm dependency lockfile and verified search-tool downloads are preserved.

| File | Role |
|---|---|
| `action.yml`, `run.sh` | Install pi from the lockfile, run the session, write the step summary |
| `package.json`, `package-lock.json` | pi version and integrity-pinned dependencies |
| `install-tools.sh` | SHA-256-pinned ripgrep and fd binaries; no sudo |
| `allowed-models.json` | Model IDs callers may use |
| `models.json` | Pinned definitions missing from pi's bundled model catalog |
| `claude-execution.jq` | Converts pi events to the Claude-compatible execution file |
| `extensions/tool-guard.ts` | Per-call tool allowlist; path tools confined to the working directory |
| `extensions/submit-result.ts` | Schema-validated `submit_result` tool for structured output |

## Usage

The search-tool installer currently targets Linux x86_64 runners (`ubuntu-24.04`).
It installs ripgrep 15.2.0 and fd 10.5.0 under `RUNNER_TEMP` and adds them to `PATH`,
so pi's `grep` and `find` work with `PI_OFFLINE=1`. Unsupported platforms fail at setup.

```yaml
permissions:
  contents: read
  id-token: write
steps:
  - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4
    with:
      persist-credentials: false
  - uses: aws-actions/configure-aws-credentials@7474bc4690e29a8392af63c5b98e7449536d5c3a # v4
    with:
      role-to-assume: arn:aws:iam::308535385114:role/gha_workflow_claude_code
      aws-region: us-east-1
      role-duration-seconds: 900
  - id: pi
    uses: ./.github/actions/pi-agent
    with:
      model: global.anthropic.claude-sonnet-5
      tools: read,grep,find,ls
      prompt: ${{ github.workspace }}/path/to/prompt.md # or literal text
      result-schema: ${{ github.workspace }}/path/to/schema.json # optional
      skills: ${{ github.workspace }}/.agents/skills/my-skill # optional
      artifact-name: my-job-pi
```

| claude-code-action | pi-agent |
|---|---|
| `--model` | `model` (from `allowed-models.json`) |
| `--allowedTools` | `tools`, enforced per call by `tool-guard` |
| `--system-prompt` | `append-system-prompt` (appended to pi's prompt, not a replacement) |
| `--json-schema` → `structured_output` | `result-schema` → `structured_output` |
| `--setting-sources ""` | always: nothing discoverable from the checkout loads |
| skills discovered from `.claude/skills` | `skills:` (explicit paths only) |
| execution file | `execution-file` output (same shape, including `structured_output`, for the review log inspector, `upload-claude-usage`, and Auto PR Triage), plus an artifact with `transcript.html`, `events.jsonl`, `result.json` |

The step summary shows the outcome, token and cost totals, which tools were offered, used,
and blocked, the result, and a link to the run artifact (open `transcript.html`).

With `result-schema`, pi validates the model's `submit_result` arguments against the schema
and returns errors for a retry; the model is reminded up to twice if it stops without
submitting. The step fails when there is no valid result, the model call errored (pi itself
exits 0 on provider errors), or a tool outside `tools` was offered or used. Treat
`structured_output` as untrusted: pass it through env vars, never `${{ }}` in a script.

`extensions:` and `skills:` load only the listed trusted paths. Skills live in
`.agents/skills` (`.claude/skills` links to it for Claude Code). Claude-only skill
frontmatter such as `hooks:` is ignored by pi, so enforce those rules outside the model.

## Lockdown

For a job that reads untrusted input, combine the action with:

- `step-security/harden-runner` with `egress-policy: block` and `disable-sudo: true` as the
  first step. pi needs `sts.us-east-1.amazonaws.com`, `bedrock-runtime.us-east-1.amazonaws.com`,
  and `registry.npmjs.org`, plus the GitHub hosts the job uses. The pinned search-tool
  downloads require `github.com` and `release-assets.githubusercontent.com`. This action never refreshes
  the model catalog.
  `upload-artifact` works without extra entries.
- No write scope in the model's job; apply effects in a separate job without AWS access.
- `bash`, `write` and `edit` are always blocked (default tools: `read,grep,find,ls`).
- Only trusted main may invoke the review workflow. See [workflow usage](../../pi/README.md).

## Models

Use an exact ID from `allowed-models.json`, including its inference-profile prefix and
version suffix: `global.` routes worldwide; `us.` stays in US regions. Bare IDs may fail
with "on-demand throughput isn't supported". Some models need a one-time AWS Marketplace
subscription by an account admin.

Before promoting a new ID into normal use, add it to the allowlist with
`"smoke_only": true` and supply its offline metadata in `models.json` if needed.
Select it in the Pi Agent workflow on trusted main, which runs the fixed
smoke prompt with only the read tool, no custom extensions or skills, and
checks for the exact expected reply. Successful smoke verifies the Bedrock
model call, not the quality of a repository review.

GPT-6.3 Astra is a smoke-only candidate based on the
[AWS model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-3-astra.html).
Its text-only Pi definition records the documented context/output limits and
short-context global pricing (an estimate, not a bill). GPT-6 Astra remains
the default until the new candidate is verified.

Offline regression tests (no AWS credentials required):

```bash
python3 -m unittest discover -s .github/actions/pi-agent/tests -v
```
