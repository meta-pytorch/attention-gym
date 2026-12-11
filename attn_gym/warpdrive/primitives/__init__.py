"""Plain CuTeDSL building blocks for kernels on warpdrive or not: SMEM box layouts, single-CTA
TMA partitioning and box copies (``tma_tiles``), and ragged TMA that clips boxes at the ends of
packed segments (``ragged_tma``). Nothing here knows about roles, channels or a model's tensor
layout. Import the modules directly: this package re-exports nothing, so a module's compile-cache
key covers only what it imports."""
