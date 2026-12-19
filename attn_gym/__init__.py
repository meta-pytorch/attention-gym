import attn_gym.linear
import attn_gym.lowp
import attn_gym.masks
import attn_gym.mla
import attn_gym.mods
import attn_gym.sparse
from attn_gym.utils import (
    benchmark_cuda_function_in_microseconds,
    calculate_tflops,
    cuda_kernel_profiler,
    get_flash_block_size,
    visualize_attention_scores,
)

__all__ = [
    "backends",
    "benchmark_cuda_function_in_microseconds",
    "calculate_tflops",
    "cuda_kernel_profiler",
    "get_flash_block_size",
    "linear",
    "lowp",
    "masks",
    "mla",
    "mods",
    "sparse",
    "visualize_attention_scores",
]

import attn_gym.backends

attn_gym.backends._load_entry_points()
