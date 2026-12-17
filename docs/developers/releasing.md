# Releasing

Attention Gym does not keep backward compatibility between releases. Users pin a version and
migrate when they bump it, usually by pointing an agent at the release notes of every version
after their pin. Those notes come from PR descriptions.

## In each PR

Add these sections to the description when they apply; use these exact headings:

- `## Upgrading`: a caller must change code or options. Show the new call and how to keep the
  old behavior if possible.
- `## Numerics`: a deliberate change to the output or gradient bits of a public operation (not
  tuned-winner variance). Name the operations, backends, dtypes and hardware, the direction and
  size of the change against the reference, and any option that restores the old bits. Projects
  with frozen golden values use these to tie each diff to a PR.

A squash merge that combines PRs lists each one in its subject, as in ``(#12, #13)``. A note missed
before merge can be added to the merged PR's description until the release is cut.

## Cutting a release

Push a `vX.Y.Z` tag. After the wheel is tested and published to PyPI, `publish-to-pypi.yml` runs
`.github/scripts/release_notes.py vX.Y.Z --publish`. It collects the sections of every PR
squash-merged since the previous tag (found from the PR numbers ending each commit subject), grouped under `## Upgrading from vPREV` and `## Numerics` with the PR
titles, and creates the GitHub release with GitHub's generated PR list below them. If the release
already exists, it puts on top only the sections the release does not already have, so rerunning
the job or writing a section by hand does not duplicate it.

Preview the notes before tagging:

```bash
python .github/scripts/release_notes.py      # PRs merged since the last tag
```
