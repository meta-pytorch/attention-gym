import math
from itertools import product

import pytest
import torch
from torch.nn.attention.flex_attention import create_mask

from attn_gym.masks import generate_sta_mask_mod_2d, generate_sta_mask_mod_3d


@pytest.mark.parametrize(
    "generate,canvas,kernel,tile,text_length",
    [
        pytest.param(generate_sta_mask_mod_2d, (8, 15), (4, 9), (2, 3), 0, id="image"),
        pytest.param(
            generate_sta_mask_mod_3d, (6, 4, 10), (2, 3, 4), (2, 1, 2), 3, id="video-text"
        ),
    ],
)
def test_sta_windows_in_tile_major_order(generate, canvas, kernel, tile, text_length):
    vision_length = math.prod(canvas)
    length = vision_length + text_length
    # Include padding on the KV axis so text attention cannot leak past the prompt.
    actual = create_mask(
        generate(canvas, kernel, tile, text_length), 1, 1, length, length + 1, device="cpu"
    )

    grid = tuple(size // step for size, step in zip(canvas, tile))
    window = tuple(size // step for size, step in zip(kernel, tile))
    tile_size = math.prod(tile)
    tiles = torch.arange(vision_length).reshape(*grid, tile_size)
    expected = torch.zeros(length, length + 1, dtype=torch.bool)
    for query in product(*(range(size) for size in grid)):
        # Shift the window as a whole at each edge, keeping its tile count fixed.
        starts = [min(max(q - k // 2, 0), n - k) for q, k, n in zip(query, window, grid)]
        neighborhood = tuple(slice(start, start + k) for start, k in zip(starts, window))
        expected[tiles[query][:, None], tiles[neighborhood].flatten()] = True
    expected[vision_length:, :length] = True
    expected[:, vision_length:length] = True
    torch.testing.assert_close(actual[0, 0], expected)
