import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { createGitHubTools } from "./github-api.mjs";

export default function (pi: ExtensionAPI) {
  const api = createGitHubTools();
  const issue_number = Type.Integer({ minimum: 1, maximum: 2147483647 });
  const pr_number = Type.Integer({ minimum: 1, maximum: 2147483647 });
  const page = Type.Optional(Type.Integer({ minimum: 1, maximum: 150 }));
  const definitions = [
    {
      name: "get_issue",
      label: "Get issue",
      description: "Read issue or PR title, body, labels and author.",
      parameters: Type.Object({ issue_number }),
    },
    {
      name: "get_issue_comments",
      label: "Get discussion",
      description: "Read issue or PR conversation, 20 comments per page.",
      parameters: Type.Object({ issue_number, page }),
    },
    {
      name: "get_pr",
      label: "Get PR",
      description: "Read PR metadata and head and base commit SHAs.",
      parameters: Type.Object({ pr_number }),
    },
    {
      name: "get_pr_files",
      label: "Get PR files",
      description: "Read 20 PR patches per page; pass the current head SHA from get_pr.",
      parameters: Type.Object({ pr_number, head_sha: Type.String({ pattern: "^[a-f0-9]{40}$" }), page }),
    },
    {
      name: "get_pr_review_comments",
      label: "Get review comments",
      description: "Read up to 20 inline PR review comments per page.",
      parameters: Type.Object({ pr_number, page }),
    },
    {
      name: "get_commit_checks",
      label: "Get commit checks",
      description: "Read combined commit status and check runs, 20 entries per page.",
      parameters: Type.Object({ sha: Type.String({ pattern: "^[a-f0-9]{40}$" }), page }),
    },
    {
      name: "search_issues",
      label: "Search issues and PRs",
      description: "Search Attention Gym only. No repo/org/user qualifiers, grouping or OR.",
      parameters: Type.Object({ query: Type.String({ minLength: 1, maxLength: 256 }) }),
    },
  ] as const;

  for (const definition of definitions) {
    pi.registerTool({
      ...definition,
      async execute(_id, args, signal) {
        const result = await api[definition.name](args, signal);
        return { content: [{ type: "text", text: JSON.stringify(result) }], details: undefined };
      },
    });
  }
}
