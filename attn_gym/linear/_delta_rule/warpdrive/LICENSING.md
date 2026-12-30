# Licensing

The warpdrive kernels and launch bundles adapt NVIDIA's `cudnn-frontend`
(`python/cudnn/linear_attention/frost/`) to Attention Gym. The GDN kernels derive from
v1.30.0. The Mamba2 128-token backward, checkpoint recompute, shared chunk helpers
(`mamba2_chunk128.py`), reverse summary (`mamba2_bprop_summary.py`), and chain and prefix
bundles adapt revision `a2e1aec9`. Each source file's header gives its licence (an SPDX
`SPDX-License-Identifier:` tag, or the repository's BSD header):

| Tag | Files | Terms |
| --- | --- | --- |
| `Apache-2.0` | the kernels, `piece_chain.py`, `work_tables.py`, `blockwise_inverse.py`, `common.py`, `work_item.py`, `gate_scan.py`, `raw_signals.py`, `kda_common.py`, `state_rows.py` and `bundles/*` except the BSD files below | [LICENSE.txt](LICENSE.txt) and [NOTICE](NOTICE) |
| `MIT` | `ptx.py`, `umma.py` (derived from the upstream tile helpers) | [LICENSE-MIT.txt](LICENSE-MIT.txt) |
| `BSD-3-Clause` | `contract.py`, `ragged.py`, `state_seed.py`, `tmem_tiles.py`, `drivers/*`, `launchers/*`, `bundles/tvm_ffi.py`, `bundles/mamba2_forward.py`, `mamba2_gate_grad.py` (Attention Gym code; the box helpers once adapted in `ragged.py` were rewritten as `attn_gym/warpdrive/primitives/`) | the repository [LICENSE](../../../../LICENSE) |
| `BSD-3-Clause AND Apache-2.0` | `mamba2_decay.py` (Attention Gym decay math and scalar helpers moved from the Mamba2 prefill); `mamba2_chunk128.py` (Attention Gym precision options and tile/scan helpers adapted from the Mamba2 kernels) | the repository [LICENSE](../../../../LICENSE), [LICENSE.txt](LICENSE.txt) and [NOTICE](NOTICE) |

`LICENSE.txt`, `LICENSE-MIT.txt` and `NOTICE` are copied unchanged from `cudnn-frontend` at tag
`v1.30.0`. `NOTICE` also names upstream's `LICENSING.md` and `THIRD_PARTY_LICENSES.txt`; they
are not reproduced here because no file in this package derives from the third-party code they
cover.
