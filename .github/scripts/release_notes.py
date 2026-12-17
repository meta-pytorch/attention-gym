"""Collect the upgrade and numerics notes of a release from the descriptions of its merged PRs.

    python .github/scripts/release_notes.py                     # preview: PRs since the last tag
    python .github/scripts/release_notes.py v0.0.22 --publish   # what the tag pipeline runs

PRs declare these notes under ``## Upgrading`` and ``## Numerics`` (docs/developers/releasing.md).
``--publish`` creates the GitHub release for a tag with the notes above GitHub's generated PR list,
or puts them on top of a release that already exists.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess

UPGRADING = "Upgrading"
NUMERICS = "Numerics"
SECTION_HEADING = re.compile(r"## +(.+?)\s*$")
LEADING_BLANK_LINES = re.compile(r"^\s*\n")
CODE_FENCE = re.compile(r"\s*(```+|~~~+)")
# Squash subjects end in the PRs they merged: "(#12)" or "(#12, #13)". A stack range such as
# "(#762-#773)" is not expanded: interior numbers can be unrelated PRs merged separately.
MERGED_PRS = re.compile(r"\((#\d+(?:, #\d+)*)\)$")
REVERT = re.compile(r'^Revert "(.*)"')
EMPTY_NOTES = {"", "none", "n/a"}
GRAPHQL_BATCH = 50


def run(*args: str, input: str | None = None) -> str:
    return subprocess.run(args, input=input, check=True, text=True, capture_output=True).stdout


def markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown into its level-two sections as ``(heading, body)`` pairs, skipping code blocks."""
    sections, fence = [], None
    for line in text.splitlines():
        if marker := CODE_FENCE.match(line):
            if fence is None:
                fence = marker[1]
            elif marker[1].startswith(fence) and not line[marker.end() :].strip():
                # Closes on the same character, at least as many times, and nothing after it.
                fence = None
        elif fence is None and (heading := SECTION_HEADING.match(line)):
            sections.append((heading[1], []))
            continue
        if sections:
            sections[-1][1].append(line)
    # Drop surrounding blank lines but keep the first line's indentation (an indented code block).
    return [(heading, LEADING_BLANK_LINES.sub("", "\n".join(lines)).rstrip()) for heading, lines in sections]


def previous_tag(revision: str) -> str:
    return run("git", "describe", "--tags", "--abbrev=0", "--match", "v[0-9]*", f"{revision}^").strip()


def subject_pr_numbers(subject: str) -> list[int]:
    merged = MERGED_PRS.search(subject)
    return [int(number) for number in re.findall(r"\d+", merged[1])] if merged else []


def merged_pr_numbers(since: str, until: str) -> list[int]:
    """Read the PRs squash-merged on main from commit subjects, oldest first, minus reverted ones."""
    log = run("git", "log", "--first-parent", "--reverse", "--format=%s", f"{since}..{until}")
    numbers, reverted = [], set()
    for subject in log.splitlines():
        numbers += subject_pr_numbers(subject)
        if revert := REVERT.match(subject):
            reverted.update(subject_pr_numbers(revert[1]))
    return [number for number in dict.fromkeys(numbers) if number not in reverted]


def graphql(query: str) -> dict:
    """Run a query against the repository gh resolves (checkout or ``GH_REPO``).

    A subject can end in an issue number (resolved as an empty object) or one that does not resolve
    (deleted, or a discussion); only those NOT_FOUND errors are tolerated.
    """
    arguments = ("-f", f"query={query}", "-F", "owner={owner}", "-F", "repo={repo}")
    result = subprocess.run(("gh", "api", "graphql", *arguments), check=False, text=True, capture_output=True)
    response = json.loads(result.stdout or "{}")
    unexpected = [error for error in response.get("errors", []) if error.get("type") != "NOT_FOUND"]
    if "data" not in response or unexpected:
        raise RuntimeError(f"gh api graphql failed: {result.stderr.strip() or unexpected}")
    return response["data"]


def fetch_pull_requests(numbers: list[int]) -> list[dict]:
    pull_requests = []
    for start in range(0, len(numbers), GRAPHQL_BATCH):
        fields = " ".join(
            f"pr{number}: issueOrPullRequest(number: {number}) {{ ... on PullRequest {{ number title body }} }}"
            for number in numbers[start : start + GRAPHQL_BATCH]
        )
        query = f"query($owner: String!, $repo: String!) {{ repository(owner: $owner, name: $repo) {{ {fields} }} }}"
        pull_requests += [item for item in graphql(query)["repository"].values() if item]
    return pull_requests


def release_notes(pull_requests: list[dict], since: str) -> str:
    """Group each PR's note sections under the release headings, in merge order."""
    titles = {UPGRADING: f"{UPGRADING} from {since}", NUMERICS: NUMERICS}
    entries = {heading: [] for heading in titles}
    for pull_request in pull_requests:
        for heading, body in markdown_sections(pull_request["body"] or ""):
            if heading in entries and body.strip().rstrip(".").lower() not in EMPTY_NOTES:
                entries[heading].append(f"### {pull_request['title']} (#{pull_request['number']})\n\n{body}")
    return "\n\n".join("\n\n".join([f"## {titles[heading]}", *notes]) for heading, notes in entries.items() if notes)


def publish(tag: str, since: str, notes: str) -> None:
    """Create the tag's release with the notes, or prepend the sections an existing release lacks."""
    try:
        body = run("gh", "release", "view", tag, "--json", "body", "--jq", ".body")
    except subprocess.CalledProcessError as error:
        if "release not found" not in error.stderr:
            raise
        create = ("gh", "release", "create", tag, "--verify-tag", "--generate-notes", "--notes-start-tag", since)
        run(*create, "--notes-file", "-", input=notes)
        return
    # Rerunning the pipeline, or a section written by hand, must not stack a second copy.
    present = tuple(
        kind for kind in (UPGRADING, NUMERICS) for heading, _ in markdown_sections(body) if heading.startswith(kind)
    )
    missing = [
        f"## {heading}\n\n{text}" for heading, text in markdown_sections(notes) if not heading.startswith(present)
    ]
    if missing:
        run("gh", "release", "edit", tag, "--notes-file", "-", input="\n\n".join([*missing, body]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("revision", nargs="?", default="HEAD", help="release tag or commit (default: HEAD)")
    parser.add_argument("--publish", action="store_true", help="create or update the GitHub release for the tag")
    args = parser.parse_args()
    since = previous_tag(args.revision)
    notes = release_notes(fetch_pull_requests(merged_pr_numbers(since, args.revision)), since)
    if args.publish:
        publish(args.revision, since, notes)
    else:
        print(notes or f"No PR merged after {since} declared upgrade or numerics notes.")


if __name__ == "__main__":
    main()
