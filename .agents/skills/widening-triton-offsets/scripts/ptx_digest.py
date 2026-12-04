#!/usr/bin/env python3
"""List Triton kernels whose earlier PTX is missing from a later compile cache.

usage: ptx_digest.py BEFORE_CACHE_DIR AFTER_CACHE_DIR

Each directory is a TRITON_CACHE_DIR filled by running the same tests. PTX is compared after
dropping line tables, comments, debug sections, and the source path and line a device assert
embeds, so source edits that do not change code, and the checkout's path, do not count. New
specializations in AFTER are ignored: only a BEFORE specialization that no longer appears is
reported, which means that kernel's generated code changed.
"""

import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

ASSERT_LINE = re.compile(r"st\.param\.b32\s+\[param2\],\s*\d+;")


def digests(cache_dir: Path) -> dict[str, set[str]]:
    if not cache_dir.is_dir():
        sys.exit(f"Not a Triton cache directory: {cache_dir}")
    by_kernel: dict[str, set[str]] = defaultdict(set)
    for ptx in cache_dir.glob("*/*.ptx"):
        code = []
        for line in ptx.read_text().splitlines():
            statement = line.strip()
            if statement.startswith(".section") and ".debug" in statement:
                break  # debug sections close the file and embed source paths
            directive = statement.split(maxsplit=1)[0] if statement else ""
            if (
                directive in (".loc", ".file")
                or statement.startswith("//")
                or "assertFile_" in statement
            ):
                continue  # line tables, and the source path a device assert embeds
            if "__assertfail" in statement:
                # The source line is the third parameter stored before the call.
                for index in range(len(code) - 1, max(len(code) - 12, -1), -1):
                    if ASSERT_LINE.fullmatch(code[index]):
                        code[index] = "st.param.b32 [param2], <line>;"
                        break
            if statement:
                code.append(statement)
        by_kernel[ptx.stem].add(hashlib.sha256("\n".join(code).encode()).hexdigest()[:16])
    if not by_kernel:
        sys.exit(f"No compiled PTX found in {cache_dir}")
    return by_kernel


def main() -> int:
    before, after = (digests(Path(argument)) for argument in sys.argv[1:3])
    changed = {
        kernel: len(hashes - after.get(kernel, set()))
        for kernel, hashes in before.items()
        if hashes - after.get(kernel, set())
    }
    for kernel, count in sorted(changed.items()):
        print(f"{kernel}: {count} of {len(before[kernel])} earlier specializations changed")
    print(f"{len(changed)} of {len(before)} kernels changed", file=sys.stderr)
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
