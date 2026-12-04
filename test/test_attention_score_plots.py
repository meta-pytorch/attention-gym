"""Tests for the attention-score plotting helpers in ``attn_gym.utils``."""

from __future__ import annotations

import pytest
import torch

matplotlib = pytest.importorskip("matplotlib", reason="the plotting helpers require matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from attn_gym.utils import plot_attention_scores, visualize_attention_scores


def _causal(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


def _relative_bias(score, b, h, q_idx, kv_idx):
    return score + (q_idx - kv_idx)


def _query_key(tokens: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    return torch.randn(2, 2, tokens, 16), torch.randn(2, 2, tokens, 16)


def test_plot_attention_scores_masks_scores_and_labels_selected_head():
    query, key = _query_key()
    fig = plot_attention_scores(
        query,
        key,
        score_mod=_relative_bias,
        mask_mod=_causal,
        device="cpu",
        name="relative_bias",
        batch_idx=1,
        head_idx=1,
        figsize=(6, 5),
    )
    try:
        ax = fig.axes[0]
        image = torch.as_tensor(ax.get_images()[0].get_array().data)
        assert ax.get_title() == "Relative Bias\nBatch 1, Head 1"
        assert tuple(fig.get_size_inches()) == (6, 5)
        assert torch.isneginf(image.triu(diagonal=1)[0, 1:]).all()
        assert torch.isfinite(image.diagonal()).all()
        assert [label.get_text() for label in ax.get_yticklabels()] == [f"Q{i}" for i in range(8)]
    finally:
        plt.close(fig)


def test_visualize_attention_scores_saves_png_and_closes_figure(tmp_path, capsys):
    query, key = _query_key()
    open_figures = plt.get_fignums()

    visualize_attention_scores(
        query, key, mask_mod=_causal, device="cpu", name="causal", path=tmp_path / "causal"
    )

    saved = tmp_path / "causal.png"
    assert saved.read_bytes().startswith(b"\x89PNG")
    assert capsys.readouterr().out == f"Visualization saved as {saved}\n"
    assert plt.get_fignums() == open_figures


def test_attention_score_plots_require_a_modification():
    query, key = _query_key()
    with pytest.raises(AssertionError, match="Must provide either score_mod or mask_mod"):
        plot_attention_scores(query, key, device="cpu")
