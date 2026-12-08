"""Generates a STA mask"""

import torch
from torch import BoolTensor, IntTensor
from torch.nn.attention.flex_attention import _mask_mod_signature


def generate_sta_mask_mod_2d(
    canvas_hw: tuple[int, int],
    kernel_hw: tuple[int, int],
    tile_hw: tuple[int, int],
    text_seq_len: int = 0,
) -> _mask_mod_signature:
    """Generates a 2D STA mask with a given kernel size.

    Args:
        canvas_hw (Tuple[int, int]): The shape of the canvas (height, width).
        kernel_hw (Tuple[int, int]): The shape of the kernel (height, width).
        tile_hw (Tuple[int, int]): The shape of the tile (height, width).
        text_seq_len (int): The length of the text sequence for masking.
    """
    return _generate_sta_mask_mod(canvas_hw, kernel_hw, tile_hw, text_seq_len, video=False)


def generate_sta_mask_mod_3d(
    canvas_twh: tuple[int, int, int],
    kernel_twh: tuple[int, int, int],
    tile_twh: tuple[int, int, int],
    text_seq_len: int = 0,
) -> _mask_mod_signature:
    """Generates a 3D STA mask with a given kernel size.

    Args:
        canvas_twh (Tuple[int, int, int]): The shape of the canvas (time, height, width).
        kernel_twh (Tuple[int, int, int]): The shape of the kernel (time, height, width).
        tile_twh (Tuple[int, int, int]): The shape of the tile (time, height, width).
        text_seq_len (int): The length of the text sequence for masking.
    """
    return _generate_sta_mask_mod(canvas_twh, kernel_twh, tile_twh, text_seq_len, video=True)


def _generate_sta_mask_mod(
    canvas: tuple[int, ...],
    kernel: tuple[int, ...],
    tile: tuple[int, ...],
    text_seq_len: int,
    *,
    video: bool,
) -> _mask_mod_signature:
    if video:
        ct, ch, cw = canvas
        kt, kh, kw = kernel
        tt, th, tw = tile
        name = f"sta_3d_c{ct}x{ch}x{cw}_k{kt}x{kh}x{kw}_t{tt}x{th}x{tw}"
    else:
        ch, cw = canvas
        kh, kw = kernel
        th, tw = tile
        ct = kt = tt = 1
        name = f"sta_2d_c{ch}x{cw}_k{kh}x{kw}_t{th}x{tw}"
    grid_t = _tile_count(ct, tt, "Canvas", "time")
    grid_h = _tile_count(ch, th, "Canvas", "height")
    grid_w = _tile_count(cw, tw, "Canvas", "width")
    window_t = _tile_count(kt, tt, "Kernel", "time")
    window_h = _tile_count(kh, th, "Kernel", "height")
    window_w = _tile_count(kw, tw, "Kernel", "width")
    tile_numel = tt * th * tw
    plane = grid_h * grid_w
    vision_seq_len = ct * ch * cw

    def sta_mask_mod(
        b: IntTensor, h: IntTensor, q_idx: IntTensor, kv_idx: IntTensor
    ) -> BoolTensor:
        vision_mask = (q_idx < vision_seq_len) & (kv_idx < vision_seq_len)
        q, kv = q_idx // tile_numel, kv_idx // tile_numel
        w_mask = _tile_in_window(q % grid_w, kv % grid_w, grid_w, window_w)
        if video:
            t_mask = _tile_in_window(q // plane, kv // plane, grid_t, window_t)
            vision_mask = vision_mask & t_mask
            q, kv = q % plane, kv % plane
        h_mask = _tile_in_window(q // grid_w, kv // grid_w, grid_h, window_h)
        text_mask = ((q_idx >= vision_seq_len) | (kv_idx >= vision_seq_len)) & (
            kv_idx < vision_seq_len + text_seq_len
        )
        return (vision_mask & h_mask & w_mask) | text_mask

    sta_mask_mod.__name__ = name
    return sta_mask_mod


def _tile_count(size: int, step: int, label: str, axis: str) -> int:
    assert size % step == 0, f"{label} {axis} {size} is not divisible by tile {axis} {step}"
    return size // step


def _tile_in_window(q: IntTensor, kv: IntTensor, size: int, window: int) -> BoolTensor:
    left, right = window // 2, (window - 1) // 2
    center = q.clamp(left, size - 1 - right)
    return (kv >= center - left) & (kv <= center + right)


def main(device: str = "cpu"):
    """Visualize the attention scores of STA mask mod.
    Original repo: https://github.com/hao-ai-lab/FastVideo
    See blog: https://hao-ai-lab.github.io/blogs/sta/
    For reference on how to use a Sliding Tile Attention (STA) module, checkout:
        1, https://github.com/hao-ai-lab/FastVideo/blob/6ef8fcb61d5046d22b51a6ef5ef312731cef503d/fastvideo/v1/attention/backends/sliding_tile_attn.py#L105
        2, https://github.com/fla-org/fla-zoo/blob/main/flazoo/models/attentions.py#L702

    Note that this version alters some of the original code for better readability and include a 2d use case.
    Args:
        device (str): Device to use for computation. Defaults
    """
    from attn_gym import visualize_attention_scores

    B, H, CANVAS_TIME, CANVAS_HEIGHT, CANVAS_WIDTH, HEAD_DIM = 1, 1, 24, 24, 24, 8
    KERNEL_T, KERNEL_H, KERNEL_W = 12, 12, 12
    TILE_T, TILE_H, TILE_W = 4, 4, 4

    def make_tensor():
        return torch.ones(B, H, CANVAS_HEIGHT, CANVAS_WIDTH, HEAD_DIM, device=device)

    query, key = make_tensor(), make_tensor()

    sta_mask_2d = generate_sta_mask_mod_2d(
        canvas_hw=(CANVAS_HEIGHT, CANVAS_WIDTH),
        kernel_hw=(KERNEL_H, KERNEL_W),
        tile_hw=(TILE_H, TILE_W),
    )

    visualize_attention_scores(
        query.flatten(start_dim=2, end_dim=3),
        key.flatten(start_dim=2, end_dim=3),
        mask_mod=sta_mask_2d,
        device=device,
        name=sta_mask_2d.__name__,
    )

    def make_3d_tensor():
        return torch.ones(B, H, CANVAS_TIME, CANVAS_HEIGHT, CANVAS_WIDTH, HEAD_DIM, device=device)

    query_3d, key_3d = make_3d_tensor(), make_3d_tensor()

    sta_mask_3d = generate_sta_mask_mod_3d(
        canvas_twh=(CANVAS_TIME, CANVAS_HEIGHT, CANVAS_WIDTH),
        kernel_twh=(KERNEL_T, KERNEL_H, KERNEL_W),
        tile_twh=(TILE_T, TILE_H, TILE_W),
    )

    visualize_attention_scores(
        query_3d.flatten(start_dim=2, end_dim=4),
        key_3d.flatten(start_dim=2, end_dim=4),
        mask_mod=sta_mask_3d,
        device=device,
        name=sta_mask_3d.__name__,
    )


if __name__ == "__main__":
    try:
        from jsonargparse import CLI
    except ImportError:
        raise ImportError("Be sure to run: pip install -e .'[viz]'")
    CLI(main)
