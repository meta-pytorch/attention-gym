const REPO = "meta-pytorch/attention-gym";
const API = "https://api.github.com";
const PAGE_SIZE = 20;

function integer(value, name, max = 2147483647) {
  if (!Number.isSafeInteger(value) || value < 1 || value > max) {
    throw new Error(`${name} must be an integer from 1 to ${max}`);
  }
  return value;
}

function commitSha(value) {
  if (typeof value !== "string" || !/^[a-f0-9]{40}$/.test(value)) {
    throw new Error("Expected a full commit SHA");
  }
  return value;
}

function clip(value, limit) {
  if (typeof value !== "string") return null;
  return value.length <= limit
    ? value
    : `${value.slice(0, limit)}\n… [truncated ${value.length - limit} characters]`;
}

function discussion(item) {
  return {
    author: item.user?.login,
    created_at: item.created_at,
    body: clip(item.body, 8000),
  };
}

// All public methods below construct fixed, read-only GitHub requests. Do not
// expose the request helper as a model tool.
export function createGitHubTools({ request = fetch, token = process.env.GH_TOKEN } = {}) {
  if (!token) throw new Error("GH_TOKEN must be configured");
  async function get(path, query, signal) {
    const url = new URL(API + path);
    url.search = new URLSearchParams(query).toString();
    const response = await request(url, {
      method: "GET",
      redirect: "error",
      headers: {
        Accept: "application/vnd.github+json",
        Authorization: `Bearer ${token}`,
        "X-GitHub-Api-Version": "2022-11-28",
      },
      signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(30000)]) : AbortSignal.timeout(30000),
    });
    if (!response.ok) throw new Error(`GitHub read failed (HTTP ${response.status})`);
    return await response.json();
  }

  const issuePath = (issue) => `/repos/${REPO}/issues/${integer(issue, "issue_number")}`;
  const prPath = (pr) => `/repos/${REPO}/pulls/${integer(pr, "pr_number")}`;
  const paging = (page = 1) => ({ per_page: PAGE_SIZE, page: integer(page, "page", 150) });

  return {
    async get_issue({ issue_number }, signal) {
      const issue = await get(issuePath(issue_number), {}, signal);
      return {
        number: issue.number,
        title: issue.title,
        state: issue.state,
        is_pull_request: Boolean(issue.pull_request),
        labels: issue.labels.map((label) => label.name),
        ...discussion(issue),
      };
    },

    async get_issue_comments({ issue_number, page }, signal) {
      const items = await get(issuePath(issue_number) + "/comments", paging(page), signal);
      return items.map(discussion);
    },

    async get_pr({ pr_number }, signal) {
      const pr = await get(prPath(pr_number), {}, signal);
      return {
        number: pr.number,
        title: pr.title,
        state: pr.state,
        draft: pr.draft,
        head_sha: pr.head.sha,
        base_sha: pr.base.sha,
        changed_files: pr.changed_files,
        ...discussion(pr),
      };
    },

    async get_pr_files({ pr_number, head_sha, page }, signal) {
      commitSha(head_sha);
      const path = prPath(pr_number);
      async function checkHead() {
        const pr = await get(path, {}, signal);
        if (pr.head.sha !== head_sha) throw new Error("PR head changed; call get_pr again");
      }
      await checkHead();
      const files = await get(path + "/files", paging(page), signal);
      await checkHead();
      return {
        head_sha,
        files: files.map((file) => ({
          filename: file.filename,
          previous_filename: file.previous_filename,
          status: file.status,
          additions: file.additions,
          deletions: file.deletions,
          patch: clip(file.patch, 20000),
        })),
      };
    },

    async get_pr_review_comments({ pr_number, page }, signal) {
      const items = await get(prPath(pr_number) + "/comments", paging(page), signal);
      return items.map((item) => ({
        path: item.path,
        line: item.line,
        original_commit_id: item.original_commit_id,
        ...discussion(item),
      }));
    },

    async get_commit_checks({ sha, page }, signal) {
      const path = `/repos/${REPO}/commits/${commitSha(sha)}`;
      const statuses = await get(path + "/status", paging(page), signal);
      const checks = await get(path + "/check-runs", paging(page), signal);
      return {
        sha,
        state: statuses.state,
        statuses: statuses.statuses.map((status) => ({
          context: status.context,
          state: status.state,
          description: clip(status.description, 500),
        })),
        checks: checks.check_runs.map((check) => ({
          name: check.name,
          status: check.status,
          conclusion: check.conclusion,
        })),
      };
    },

    async search_issues({ query }, signal) {
      if (typeof query !== "string" || query.length === 0 || query.length > 256) {
        throw new Error("Expected a query of 1–256 characters");
      }
      const syntax = query.replace(/"(?:\\.|[^"\\])*"/g, " ");
      if (/[\p{Cc}\p{Cf}]/u.test(query) || /\b(?:repo|org|user)\s*:/i.test(query)
          || /["\\()]|\bOR\b/i.test(syntax)) {
        throw new Error("Search only Attention Gym; omit repo/org/user qualifiers, grouping and OR");
      }
      const result = await get("/search/issues", { q: `repo:${REPO} ${query}`, per_page: 10 }, signal);
      // Search syntax may broaden a query; never return a cross-repo result.
      return result.items.filter((item) =>
        Number.isSafeInteger(item.number) && item.number > 0 &&
        item.url === `${API}/repos/${REPO}/issues/${item.number}`
      ).slice(0, 10).map((item) => ({
        number: item.number,
        title: item.title,
        state: item.state,
        is_pull_request: Boolean(item.pull_request),
      }));
    },
  };
}
