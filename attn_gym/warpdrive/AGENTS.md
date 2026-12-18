# warpdrive

`attn_gym/warpdrive/` is the CuTeDSL authoring layer: roles, channels and work streams, plus
`cache/` (compile cache), `compat.py` (CuTeDSL version shims), `primitives/` (TMA tile copies,
ragged TMA) and `profiler/` (intra-kernel profiler).

- Nothing under this directory imports the rest of `attn_gym`
  (`test/warpdrive/test_warpdrive_boundary.py`).
- Keep `docs/warpdrive/` in step with this code. Read the docs from the checkout you are
  changing.
- Keep the Qwen3-0.6B megakernel (`examples/qwen_megakernel/`) a dense, batch-one teaching
  example. Model families, chat and serving are outside its scope.
- Load the `authoring-warpdrive` skill for kernels and ports. Validate with
  [testing tiers](../../docs/warpdrive/testing.md).
