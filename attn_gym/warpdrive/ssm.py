"""Device-side raw-step transform shared by the Mamba2 scans."""

import cutlass
from cutlass import Float32, cute


@cute.jit
def step_transform(raw, bias, dt_softplus: cutlass.Constexpr[bool], limits: cutlass.Constexpr):
    """Bias, optionally softplus, then clamp; NaNs propagate and ``(0, inf)`` is no clamp."""
    dt = Float32(raw) + bias
    if cutlass.const_expr(dt_softplus):
        if dt <= 20.0:
            # log1p keeps tiny steps that log(1 + exp(dt)) rounds to zero below dt = -16.
            dt = cute.math.log1p(cute.math.exp(dt))
    if cutlass.const_expr(limits != (0.0, float("inf"))):
        dt = cute.math.min(
            cute.math.max(dt, Float32(limits[0]), propagate_nan=True),
            Float32(limits[1]),
            propagate_nan=True,
        )
    return dt
