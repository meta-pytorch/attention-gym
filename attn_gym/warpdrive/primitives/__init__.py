"""Plain CuTeDSL building blocks for kernels on warpdrive or not: SMEM box layouts, TMA
partitioning and copies (``tma_tiles``), ragged TMA that clips boxes at the ends of packed
segments (``ragged_tma``), sparse gather copies, swizzled SMEM addressing, warp binary search
and duplicate-index chaining (``gather_copy``), ``tcgen05`` descriptor bitfield encoders, TMEM copy,
and ``.ws`` MMA helpers (``tcgen05_desc``), and setting a CUDA-graph conditional node from a kernel
(``graph_cond``). Nothing here knows about roles, channels or a model's tensor layout.
Import the modules directly: this package re-exports nothing, so a module's compile-cache key
covers only what it imports."""
