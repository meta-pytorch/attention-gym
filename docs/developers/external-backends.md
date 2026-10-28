# External Backends

External packages can provide fused implementations of `chunk_kda`, `chunk_gdn`, and `chunk_mamba2`
for other PyTorch device types. Register them through the public `attn_gym.backends` module; the
`attn_gym._backends` package remains private. Other operations do not yet consult this registry.

## Policy & Non-Goals

- **No in-tree vendor kernels.** Attention Gym has no CI hardware for Trainium, XPU, TPU or
  Ascend. Backends without hardware coverage would bitrot, so vendor kernels belong in
  out-of-tree plugins with their own testing.
- **No `torch.library` at the public operation boundary.** Training backends own different
  saved tensors and fake implementations, and public `kernel_options` dictionaries and custom
  structs do not fit a single operator schema. Plugins own their `autograd.Function` and
  `torch.library` or XLA operations underneath the public API.
- **No CUDA option parsing before device dispatch.** Each fused device backend owns which
  `kernel_options` it accepts and rejects. Shared shape validation and `resolve_scale` run
  before dispatch; the options pass through untouched.
- **No device branching in frameworks.** Callers such as TorchTitan and vLLM should forward
  `kernel_options` verbatim instead of selecting device-specific implementations themselves.

## Architecture

`impl="fused"` looks up a handler by operation name and `device.type`. If none is registered,
execution follows the built-in CUDA path, which rejects unsupported devices rather than falling
back to the reference. `impl="reference"` never consults the registry: it retains built-in
option validation, then ignores those options for execution.

```mermaid
flowchart TD
    Caller["TorchTitan / vLLM / user: chunk_kda(..., kernel_options)"]
    Val["shape checks + resolve_scale (options untouched)"]
    Impl{"impl"}
    Ref["eager reference: validate built-in options, then ignore them"]
    Dev{"registered handler for operation + device.type?"}
    EP(["entry points: scanned once on import"])
    CudaOpts["CUDA: strict validate_kernel_options"]
    ExtOpts["plugin: parses its own kernel_options"]
    Pick{"CUDA backend"}
    WD["Warpdrive / CuTeDSL"]
    Tri["Triton"]
    ExtOp["plugin autograd.Function + custom_op / XLA"]

    Caller --> Val
    Val --> Impl
    Impl -->|reference| Ref
    Impl -->|fused| Dev
    EP -.->|register| Dev
    Dev -->|no| CudaOpts
    Dev -->|yes| ExtOpts
    CudaOpts --> Pick
    Pick -->|warpdrive selected| WD
    Pick -->|Triton selected| Tri
    ExtOpts --> ExtOp
```

CUDA backend selection still follows the caller's options and device support; see
[Chunk backend selection](../linear.md#chunk-backend-selection).

## Registering a backend

An external package registers a handler for each supported operation and device type:

```python
from attn_gym.backends import register_device_backend

register_device_backend("chunk_gdn", "neuron", my_chunk_gdn)
```

Handlers are invoked with a fixed call shape after shared semantic validation:

- **`chunk_gdn`:** `handler(q, k, v, gate, beta, initial_state, *, cu_seqlens, scale, output_final_state, kernel_options)`
- **`chunk_kda`:** `handler(q, k, v, gate, beta, initial_state, *, cu_seqlens, scale, output_final_state, fastmath, kernel_options)`
- **`chunk_mamba2`:** `handler(x, dt, A, B, C, D, z, initial_state, *, dt_bias, dt_softplus, dt_limit, cu_seqlens, output_final_state, kernel_options)`

Tensor inputs arrive uncast (`dt` is the raw step size for Mamba2), KDA/GDN `scale` is resolved
to a float, and `kernel_options` is the original mapping or `None` (not a CUDA-normalized options object).
For example, a plugin may accept `{"neuron_lnc": 2}` even though the built-in CUDA validator
rejects that key. The handler must return the same `(output, final_state)` tuple as the public
operation and implement its mathematical, state, and autograd contracts. Built-in `"cuda"` cannot
be overridden through `register_device_backend`.

`get_device_backend(op_name, device_type)` returns the registered handler or `None`.
Registering the same pair replaces its handler; `unregister_device_backend(op_name, device_type)`
removes it, restoring the built-in path.

### Automatic registration from site-packages

To register automatically when a plugin is installed in `site-packages`, declare an entry point
in the plugin's `pyproject.toml`. Name it after the device type and point it to a zero-argument
registration function:

```toml
[project.entry-points."attn_gym.backends"]
neuron = "my_package.attn_gym:register"
```

```python
# my_package/attn_gym.py
from attn_gym.backends import register_device_backend
from my_package.kernels import chunk_gdn, chunk_kda


def register():
    register_device_backend("chunk_gdn", "neuron", chunk_gdn)
    register_device_backend("chunk_kda", "neuron", chunk_kda)
```

Importing `attn_gym` runs `attn_gym.backends._load_entry_points()` once after package
initialization, discovering `importlib.metadata.entry_points(group="attn_gym.backends")` and
calling `entry_point.load()()` for each entry point. If a plugin raises during load, Attention
Gym emits a `RuntimeWarning` naming the entry point and continues loading remaining plugins.
No explicit plugin import is needed in user code, and handler lookup is a single dictionary
lookup with no entry-point scans or discovery-related graph breaks on the dispatch path.

## Adding device dispatch to an operation

Keep shared semantic checks in the public API and extract all CUDA-specific option resolution,
casting and kernel selection into a private CUDA implementation. Pass raw options to
`dispatch_fused`:

```python
from attn_gym.backends import dispatch_fused

# In chunk_gdn, after resolve_impl, validate_gdn_inputs and resolve_scale:
if selected_impl is Impl.FUSED:
    return dispatch_fused(
        "chunk_gdn",
        q.device,
        _chunk_gdn_cuda,
        q, k, v, gate, beta, initial_state,
        cu_seqlens=cu_seqlens,
        scale=scale,
        output_final_state=output_final_state,
        kernel_options=kernel_options,
    )
```

`dispatch_fused` (in `attn_gym/backends.py`) calls the registered handler if present,
otherwise `cuda_impl`, using `ParamSpec` and `TypeVar` to preserve argument and return type
checking against `cuda_impl`.

The reference branch keeps its existing built-in `kernel_options` validation separately. This
preserves reference validation errors without imposing CUDA options on external fused backends.
