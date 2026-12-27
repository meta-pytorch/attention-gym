import test from "node:test";
import assert from "node:assert/strict";
import { createGitHubTools } from "./github-api.mjs";

const API = "https://api.github.com/repos/meta-pytorch/attention-gym";
const SHA = "a".repeat(40);

function fixture(...responses) {
  const calls = [];
  const request = async (url, options) => {
    calls.push(url.href);
    assert.equal(url.origin, "https://api.github.com");
    assert.equal(options.method, "GET");
    assert.equal(options.redirect, "error");
    assert.equal(options.headers.Authorization, "Bearer test-token");
    assert.ok(responses.length, "unexpected GitHub request");
    return { ok: true, json: async () => responses.shift() };
  };
  const tools = createGitHubTools({ request, token: "test-token" });
  return { calls, tools };
}

test("read tools build only repo-scoped paths and bound pagination", async () => {
  const { calls, tools } = fixture(
    { number: 4, title: "issue", labels: [{ name: "bug" }], body: "text", user: { login: "user" } },
    [{ body: "comment" }],
    { number: 5, head: { sha: SHA }, base: { sha: "b".repeat(40) }, changed_files: 1 },
    [{ path: "f.py", line: 3, body: "review" }],
  );
  assert.equal((await tools.get_issue({ issue_number: 4 })).author, "user");
  assert.equal((await tools.get_issue_comments({ issue_number: 4, page: 2 }))[0].body, "comment");
  assert.equal((await tools.get_pr({ pr_number: 5 })).head_sha, SHA);
  assert.equal((await tools.get_pr_review_comments({ pr_number: 5 }))[0].path, "f.py");
  assert.deepEqual(calls, [
    API + "/issues/4",
    API + "/issues/4/comments?per_page=20&page=2",
    API + "/pulls/5",
    API + "/pulls/5/comments?per_page=20&page=1",
  ]);
});

test("invalid identifiers, pages and widened search reject before an API call", async () => {
  const { calls, tools } = fixture();
  await assert.rejects(tools.get_issue({ issue_number: "1/../../" }));
  await assert.rejects(tools.get_pr({ pr_number: 0 }));
  await assert.rejects(tools.get_issue_comments({ issue_number: 1, page: 151 }));
  await assert.rejects(tools.get_pr_files({ pr_number: 1, head_sha: "main" }));
  for (const query of ["repo:other/repo", "word OR word", "org:other", "abc\n", "word (foo)"]) {
    await assert.rejects(tools.search_issues({ query }));
  }
  assert.deepEqual(calls, []);
});

test("search independently filters cross-repository results", async () => {
  const { calls, tools } = fixture({ items: [
    { number: 1, url: API + "/issues/1", title: "keep" },
    { number: 2, url: "https://api.github.com/repos/other/repo/issues/2", title: "discard" },
  ] });
  assert.equal((await tools.search_issues({ query: "warp drive" })).length, 1);
  const url = new URL(calls[0]);
  assert.equal(url.pathname, "/search/issues");
  assert.equal(url.searchParams.get("q"), "repo:meta-pytorch/attention-gym warp drive");
});

test("PR patches are bounded and labeled with the checked head", async () => {
  const head = { head: { sha: SHA } };
  const { calls, tools } = fixture(head, [
    { filename: "a", patch: "x".repeat(21000) },
    { filename: "b", status: "renamed", previous_filename: "c" },
  ], head);
  const result = await tools.get_pr_files({ pr_number: 3, head_sha: SHA, page: 2 });
  assert.equal(result.head_sha, SHA);
  assert.match(result.files[0].patch, /truncated 1000 characters/);
  assert.equal(result.files[1].patch, null);
  assert.deepEqual(calls, [
    API + "/pulls/3",
    API + "/pulls/3/files?per_page=20&page=2",
    API + "/pulls/3",
  ]);
});

test("a changed PR head prevents returning inconsistent patches", async () => {
  const { tools } = fixture(
    { head: { sha: SHA } },
    [{ filename: "a", patch: "x" }],
    { head: { sha: "b".repeat(40) } },
  );
  await assert.rejects(
    tools.get_pr_files({ pr_number: 3, head_sha: SHA }),
    /PR head changed/,
  );
});

test("commit checks are scoped, paged and read-only", async () => {
  const { calls, tools } = fixture(
    { state: "pending", statuses: [{ context: "lint", state: "success" }] },
    { check_runs: [{ name: "tests", status: "in_progress", conclusion: null }] },
  );
  const result = await tools.get_commit_checks({ sha: SHA, page: 2 });
  assert.equal(result.statuses[0].context, "lint");
  assert.equal(result.checks[0].status, "in_progress");
  assert.deepEqual(calls, [
    API + `/commits/${SHA}/status?per_page=20&page=2`,
    API + `/commits/${SHA}/check-runs?per_page=20&page=2`,
  ]);
  await assert.rejects(tools.get_commit_checks({ sha: "main" }));
  assert.equal(calls.length, 2);
});
