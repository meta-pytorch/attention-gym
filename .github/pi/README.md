# Pi Agent

Maintainers with repository write access can request a checklist-based review
by commenting `@pi review` on a pull request. Pi follows the trusted-main
[REVIEW.md](../../REVIEW.md), loads applicable AGENTS.md files, design guidance,
and skills, then checks the PR against concrete established patterns.
Edit REVIEW.md to evolve the checklist without changing the workflow.

`@pi <question>` also works on issues and PRs. Use **Actions → Pi Agent → Run
workflow** on `main` for a standalone question or review (include the PR number),
or to select a different Bedrock model. The answer is posted to the triggering
issue or PR; manual runs report the answer in the run summary. Mentions are
neutralized in posted answers; the exact transcript is available as a run artifact.

Pi can search/read the source on trusted `main`, inspect issues and discussions,
read proposed PR patches and review comments, search issues/PRs, and inspect
commit checks. It does not check out or run PR code, edit files, push, or invoke
a shell. PR file reads check the requested head immediately before and after
each page; a changing head is rejected. Very large patches may be truncated
or unavailable via the GitHub API.

The workflow uses our [local Pi composite](../actions/pi-agent/README.md),
vendored from a pinned PyTorch revision, with lockfile-pinned dependencies. It disables checkout-based extension, context, and skill discovery and
enforces the tool allowlist. Explicit extensions are trusted main files.
Keep GitHub requests read-only and bounded; add mutating operations only as
separate workflows with an independent authorization and result-validation
boundary, never by adding arbitrary shell commands or write credentials to
this review job.

The Bedrock `answer` job uses read-scoped GitHub permissions. The separate
`publish` job can post text to the triggering issue only and has no AWS
session. All prompts, model output, and transcripts are public; do not supply
private data or credentials.

Before enabling, confirm the existing `bedrock` environment permits only
trusted default-branch jobs, the OIDC role permits this repository and the
selected model. Once merged, use a small manual question to verify Bedrock
access and the run artifact. Do not test the workflow from a PR branch.

GPT-6 Astra is the default. Select `global.openai.gpt-6.3-astra` on a trusted-main
manual run to test the newer model; this selection runs only a fixed smoke
prompt, ignores the question, does not load custom tools, and never posts a comment.
It remains smoke-only until a successful run verifies Bedrock access.

Offline read-tool tests:

```bash
node --test .github/pi/github-api.test.mjs
```

They use fixtures, not live GitHub or Bedrock calls.
