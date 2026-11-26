"""Compile the existing plain TMA toy using the experimental managed reuse lowering.

From the repository root:

    out=$(mktemp -d "$PWD/agent_space/reuse-first.XXXXXX")
    CUTE_DSL_ARCH=sm_100a CUTE_DSL_KEEP=ptx CUTE_DSL_DUMP_DIR="$out" \
      .venv/bin/python -m formal.warpdrive.experiments.first
    cp "$out"/*.sm_100a.ptx formal/warpdrive/fixtures/reuse-first.ptx

Add --run N to execute exactly N epochs on a reserved Blackwell GPU.
"""

import argparse

from test.warpdrive.test_warpdrive_hardening import (
    DELAY,
    SingleCta,
    compile_tma_toy,
    make_tma_toy,
    run_tma_toy,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, metavar="N", help="check N epochs on the GPU")
    args = parser.parse_args()
    if args.run is not None and args.run < 0:
        parser.error("--run must be non-negative")
    op = make_tma_toy(SingleCta(), wait="reuse")
    if args.run is None:
        compile_tma_toy.__wrapped__(op)  # trace from fake tensors without either warpdrive cache
    else:
        run_tma_toy(op, n=args.run, delay=DELAY)
    print(op.describe())


if __name__ == "__main__":
    main()
