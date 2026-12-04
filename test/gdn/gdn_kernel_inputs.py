"""Inputs to standalone Warpdrive GDN stages, independent of the production work planner."""

from collections.abc import Mapping, Sequence

import torch


def chunk_inverses(
    k: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    cu: torch.Tensor,
    *,
    chunk_limits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the T pass with poisoned tiles so an unwritten row stays distinguishable."""
    from attn_gym.linear._delta_rule.warpdrive import gdn_tinv
    from attn_gym.linear._delta_rule.warpdrive.common import chunk_series_rows

    tokens, heads = gate.shape
    rows = chunk_series_rows(tokens, cu.numel() - 1, gdn_tinv.B_T)
    tinv = k.new_full((rows, heads, gdn_tinv.B_T, gdn_tinv.B_T), float("nan"))
    table = cu.new_full((rows, 4), -1)
    count = cu.new_zeros(1)
    gdn_tinv.gdn_tinv(k, gate, beta, cu, tinv, table, count, chunk_limits=chunk_limits)
    return tinv, table, count


def summary_work_table(
    cu: torch.Tensor,
    heads: int,
    *,
    order: Sequence[int] | None = None,
    extra_rows: int = 0,
    chunk_ranges: Mapping[int, tuple[int, int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One row per listed (piece, head), followed by garbage rows the launch must not run.

    A row covers the whole piece unless its item specifies chunks ``[begin, end)``.
    """
    from attn_gym.linear._delta_rule.warpdrive.gdn_tinv import B_T

    starts = cu.tolist()
    if order is None:
        order = range((len(starts) - 1) * heads)
    rows = []
    ranges = {} if chunk_ranges is None else chunk_ranges
    for item in order:
        piece, head = divmod(item, heads)
        start, stop = starts[piece : piece + 2]
        chunks = (stop - start + B_T - 1) // B_T
        begin, end = ranges.get(item, (0, chunks))
        rows.append([piece, head, begin, end, begin, end, start, stop, -1, -1])
    rows += [[10**6, 10**6, 0, 10**6, 0, 10**6, 0, 10**6, -1, -1]] * extra_rows
    return cu.new_tensor(rows).reshape(-1, 10), cu.new_tensor([len(order)])
