"""One attention half and its MLP half in a single Qwen4 cooperative launch.

Both halves use ``common.HalfKernel``'s weight ring, work cursor and epoch. Their scratch
slices are disjoint; only the four-stream residual crosses the boundary. Every attention
inject publishes its residual features and the MLP mixer waits on those features, not on a
grid barrier. PLE (when present) precedes this launch and the final mixer/head follow it.
"""

from attn_gym.warpdrive.cache import jit_cache
from attn_gym.warpdrive.examples.qwen4_megakernel import common, gdn_half, indexed_half, mlp_half


class VisitKernel(mlp_half.MlpRows, common.HalfKernel):
    def __init__(self, hidden: int, rank: int, eps: float, width: int, experts: int, top_k: int):
        super().__init__(hidden, rank, eps)
        self.init_mlp(width, experts, top_k)

    def get_name(self):
        return f"qwen4_visit_{self.kind}_h{self.hidden}_r{self.rank}_i{self.width}_e{self.experts}k{self.top_k}"


class GdnVisitKernel(gdn_half.GdnRows, VisitKernel):
    kind = "gdn"
    half_kinds = (gdn_half.GdnKernel, mlp_half.MlpKernel)

    def __init__(self, hidden: int, rank: int, eps: float, width: int, experts: int, top_k: int):
        super().__init__(hidden, rank, eps, width, experts, top_k)
        self.init_gdn()


class IndexedVisitKernel(indexed_half.IndexedRows, VisitKernel):
    kind = "indexed"
    half_kinds = (indexed_half.IndexedKernel, mlp_half.MlpKernel)

    def __init__(self, hidden: int, rank: int, eps: float, width: int, experts: int, top_k: int):
        super().__init__(hidden, rank, eps, width, experts, top_k)
        self.init_indexed()


@jit_cache
def compile_visit(op: VisitKernel):
    return common.compile_halves(op)


class Visit:
    """Private launch state for one layer kind. Calls must run on one stream, with disjoint
    input and output residuals. The table (not the binary) depends on indexed cache capacity.
    """

    def __init__(self, config, *, linear: bool, max_len: int, device="cuda", checked=False):
        cls = GdnVisitKernel if linear else IndexedVisitKernel
        op = cls.get_or_build(
            config.hidden_size,
            config.hc_lowrank,
            config.rms_eps,
            config.moe_intermediate_size,
            config.num_experts,
            config.experts_per_token,
            checked=checked,
            alias_check="strict",
        )
        if linear:
            attention_rows = gdn_half.GdnRows.body_rows(op)
            self.attention_args = gdn_half.body_args
        else:
            workspace = indexed_half.IndexedWorkspace(config, max_len=max_len, device=device)
            attention_rows = indexed_half.indexed_rows(max_len)
            self.attention_args = workspace.args
        rows = common.half_rows(op, attention_rows) + [
            [common.HALF_STRIDE + code, a, b]
            for code, a, b in common.half_rows(op, mlp_half.MlpRows.body_rows(op), half=1)
        ]
        self.launch = common.launch_of(op, lambda ctas: rows, device)

    def kernels(self) -> list[tuple]:
        return [(compile_visit, self.launch.op)]

    def __call__(self, layer, caches, h, pos, h_out):
        common.run_halves(
            compile_visit,
            self.launch,
            (layer.attn_hc, layer.mlp_hc),
            (self.attention_args(layer.mixer, *caches, pos), mlp_half.body_args(layer.moe)),
            h,
            h_out,
        )
