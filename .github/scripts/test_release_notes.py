"""Test collecting PR notes into GitHub release notes with only the Python standard library."""

import json
import subprocess
import unittest
from unittest.mock import patch

from release_notes import fetch_pull_requests, markdown_sections, merged_pr_numbers, publish, release_notes

BT = "`"
FENCE = BT * 3
KDA_UPGRADE = (
    'Pass ``kernel_options={"backend": "fused"}`` to keep Triton.\n\n'
    f"{FENCE}bash\n## not a section\npip install attn-gym\n{FENCE}\n\n"
    f"{FENCE}{BT}markdown\n{FENCE}\n## Numerics\n{FENCE}\n{FENCE}{BT}\n\n### Details\n\nSee #871."
)
UPGRADING = "## Upgrading from v0.0.21\n\n### PR 1 (#1)\n\nRename ``schedule=``."
NUMERICS = "## Numerics\n\n### PR 2 (#2)\n\nKDA BF16 outputs change bits."
NOTES = f"{UPGRADING}\n\n{NUMERICS}"


def pull_request(number: int, body: str | None) -> dict:
    return {"number": number, "title": f"PR {number}", "body": body}


class ReleaseNotesTest(unittest.TestCase):
    def test_collects_declared_sections_in_merge_order(self):
        pull_requests = [
            pull_request(1, f"## Summary\n\nx\n\n## Upgrading\n\n{KDA_UPGRADE}\n\n## Validation\n\ny"),
            pull_request(2, "## Numerics\r\n\r\nKDA BF16 outputs change bits.\r\n"),
            pull_request(3, "## Upgrading\n\nNone.\n\n## Numerics\n\n"),
            pull_request(4, None),
            pull_request(5, "## Upgrading\n\nRename ``schedule=``."),
        ]
        self.assertEqual(
            release_notes(pull_requests, "v0.0.21"),
            "## Upgrading from v0.0.21\n\n"
            f"### PR 1 (#1)\n\n{KDA_UPGRADE}\n\n"
            "### PR 5 (#5)\n\nRename ``schedule=``.\n\n"
            f"{NUMERICS}",
        )

    def test_sections_keep_code_blocks_intact(self):
        upgrading = "    old_call()\n    new_call()\n\n~~~markdown\n~~~python\n## Numerics\n~~~"
        text = f"## Upgrading\n\n{upgrading}\n\n## Numerics\n\nx\n"
        self.assertEqual(markdown_sections(text), [("Upgrading", upgrading), ("Numerics", "x")])

    def test_reads_merged_prs_from_squash_subjects(self):
        log = """Fix (#10)
Mention (#11) mid-subject
Fix two failures left by #809 (#12)
Stack (#13, #15)
Pair (#16, #17)
Revert "Pair (#16, #17)" (#19)
Stack range, not expanded (#20-#23)
Direct push without a PR
"""
        with patch("release_notes.run", return_value=log) as run:
            self.assertEqual(merged_pr_numbers("v1", "HEAD"), [10, 12, 13, 15, 19])
        self.assertIn("v1..HEAD", run.call_args.args)


class FetchPullRequestsTest(unittest.TestCase):
    def fetch(self, response: dict) -> list[dict]:
        completed = subprocess.CompletedProcess((), 1, stdout=json.dumps(response), stderr="gh: error")
        with patch("release_notes.subprocess.run", return_value=completed):
            return fetch_pull_requests([1, 2, 3])

    def test_drops_issues_and_unresolved_numbers_in_stack_ranges(self):
        pr = pull_request(1, "body")
        data = {"repository": {"pr1": pr, "pr2": {}, "pr3": None}}
        self.assertEqual(self.fetch({"data": data, "errors": [{"type": "NOT_FOUND"}]}), [pr])

    def test_other_errors_fail(self):
        with self.assertRaises(RuntimeError):
            self.fetch({"data": {"repository": {}}, "errors": [{"type": "FORBIDDEN"}]})
        with self.assertRaises(RuntimeError):
            self.fetch({"message": "Bad credentials"})


class PublishTest(unittest.TestCase):
    def publish_with_release(self, body: str | None, view_error: str = "release not found") -> list[tuple]:
        """Publish NOTES against a release whose body is ``body`` (``None``: ``gh release view`` fails)."""
        writes = []

        def gh(*args, input=None):
            if args[2] == "view":
                if body is None:
                    raise subprocess.CalledProcessError(1, args, stderr=view_error)
                return body
            writes.append((*args, input))
            return ""

        with patch("release_notes.run", side_effect=gh):
            publish("v0.0.22", "v0.0.21", NOTES)
        return writes

    def test_creates_missing_release_with_notes_above_generated_list(self):
        (create,) = self.publish_with_release(None)
        self.assertEqual(create[:4], ("gh", "release", "create", "v0.0.22"))
        self.assertIn("--generate-notes", create)
        self.assertEqual(create[create.index("--notes-start-tag") + 1], "v0.0.21")
        self.assertEqual(create[create.index("--notes-file") + 1], "-")
        self.assertEqual(create[-1], NOTES)

    def test_other_view_failures_do_not_create(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.publish_with_release(None, view_error="HTTP 401: Bad credentials")

    def test_prepends_missing_sections_to_existing_release_once(self):
        (edit,) = self.publish_with_release("## What's Changed\n\n* PR 2")
        self.assertEqual(edit[:4], ("gh", "release", "edit", "v0.0.22"))
        self.assertEqual(edit[edit.index("--notes-file") + 1], "-")
        self.assertEqual(edit[-1], f"{NOTES}\n\n## What's Changed\n\n* PR 2")
        self.assertEqual(self.publish_with_release(edit[-1]), [])

    def test_keeps_hand_written_sections_and_adds_the_other(self):
        hand_written = "## Upgrading from v0.0.21\n\nHand-written."
        (edit,) = self.publish_with_release(hand_written)
        self.assertEqual(edit[-1], f"{NUMERICS}\n\n{hand_written}")
        (edit,) = self.publish_with_release("## Numerics\n\nHand-written.")
        self.assertEqual(edit[-1], f"{UPGRADING}\n\n## Numerics\n\nHand-written.")


if __name__ == "__main__":
    unittest.main()
