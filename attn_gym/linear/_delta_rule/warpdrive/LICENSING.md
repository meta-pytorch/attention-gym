# Licensing

The warpdrive kernels and launch bundles are derived from NVIDIA's `cudnn-frontend` v1.30.0
(`python/cudnn/linear_attention/frost/`) and rewritten for Attention Gym on warpdrive. Each
source file's header gives its licence (an SPDX `SPDX-License-Identifier:` tag, or the
repository's BSD header):

| Tag | Files | Terms |
| --- | --- | --- |
| `Apache-2.0` | the kernels, `piece_chain.py`, `work_tables.py`, `blockwise_inverse.py`, `common.py`, `work_item.py`, `gate_scan.py`, `raw_signals.py`, `kda_common.py` and `bundles/*` except `tvm_ffi.py` | [LICENSE.txt](LICENSE.txt) and [NOTICE](NOTICE) |
| `MIT` | `ptx.py`, `umma.py` (derived from the upstream tile helpers) | [LICENSE-MIT.txt](LICENSE-MIT.txt) |
| `BSD-3-Clause` | `contract.py`, `drivers/*`, `launchers/*`, `bundles/tvm_ffi.py` (Attention Gym code) | the repository [LICENSE](../../../../LICENSE) |
| `BSD-3-Clause AND Apache-2.0` | `ragged.py` (TMA box helpers adapted from the GDN kernels, with Attention Gym's ragged box loads and stores; the ragged descriptors live in `attn_gym/warpdrive/ragged_tma.py` under the repository licence) | the repository [LICENSE](../../../../LICENSE), [LICENSE.txt](LICENSE.txt) and [NOTICE](NOTICE) |

`LICENSE.txt`, `LICENSE-MIT.txt` and `NOTICE` are copied unchanged from `cudnn-frontend` at tag
`v1.30.0`. `NOTICE` also names upstream's `LICENSING.md` and `THIRD_PARTY_LICENSES.txt`; they
are not reproduced here because no file in this package derives from the third-party code they
cover.
