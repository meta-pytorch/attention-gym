"""Qwen4-35B-A3B text decode as warpdrive launches, on the shared megakernel package
(``examples.megakernel``). Modules:

- ``ref``: the PyTorch oracle (HF's torch paths bit for bit) and checkpoint loading;
  ``fast``: its one-token step made CUDA-graph capturable (the ``torch`` backend);
- one-token stage kernels, stream-ordered launches each: ``head_kernel`` (``RowGemv``, the
  row-tile GEMV the stages share, and the LM head), ``mixer_kernel`` (embedding and
  hyper-connection mixers), ``gdn_kernel`` and ``gdn_state_kernel`` (Gated DeltaNet
  projections, convolution, norm and recurrent state), ``indexer_kernel`` and
  ``select_kernel`` (indexed-attention projections, cache writes, QSA scores and top-k),
  ``indexed_attn_kernel`` (attention over the selected tokens), ``moe_kernel`` (router,
  routed and shared experts), ``ple_kernel`` (the hashed n-gram embedding);
- cooperative layer launches: ``common`` (``HalfKernel``, the launch and its residual
  mixers), the attention halves ``gdn_half`` and ``indexed_half``, ``mlp_half``, and
  ``visit_kernel`` (an attention half and its MLP half in one launch);
- ``geometry``: the model's shape checks against the kernels' preconditions;
- ``stages``: torch stand-ins with the stages' interfaces; ``runner``: ``Qwen4Megakernel``,
  the decode step composed from the stages; ``bench``: CUDA-graph timings of torch and
  megakernel steps;
- ``chat``: the model in the megakernel chat (``attn_gym.warpdrive.examples.megakernel.chat``);
  ``serve`` and ``pi/``: its OpenAI-compatible server and Pi launcher.
"""
