"""Declarative physics-driven tuning policies for SM8x integer MMA kernels.

Four single-responsibility components reusing humming.tune.candidate:
  1. Register budget estimation calibrated on SM80/SM86 cubins.
  2. Expected-cost M-tile selection for Dense and skewed MoE routing.
  3. SMEM, residency (>= 8 warps/SM first), and pipeline-stage fitting.
  4. Unified candidate generation, physical ranking, and config materialization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from humming.config import GemmType, LayerConfig
from humming.device import current_device
from humming.tune.base import DeviceHeuristics, _estimate_compute_bound_threshold
from humming.tune.candidate import (
    CandidateAnalysis,
    ScheduleCandidate,
    TuningDecision,
    TuningProblem,
    analyze_candidate,
)
from humming.utils.math import round_up

_MAX_REGS = 255
_MIN_WARPS_PER_SM = 8


@dataclass(frozen=True)
class _ArchSpec:
    """Architecture constants separating SM80/SM87 (163 KB) and SM86/SM89 (99 KB)."""

    is_sm86: bool
    max_stages: int
    ridge_a4: float
    ridge_a8_gs: float
    ridge_a8_g0: float


_ARCH_SPECS: dict[int, _ArchSpec] = {
    80: _ArchSpec(False, 5, 18.0, 18.0, 36.0),
    87: _ArchSpec(False, 3, 18.0, 18.0, 36.0),
    86: _ArchSpec(True, 3, 48.0, 28.0, 36.0),
    89: _ArchSpec(True, 3, 48.0, 28.0, 36.0),
}


def _arch_spec(sm_version: int) -> _ArchSpec:
    return _ARCH_SPECS.get(sm_version, _ARCH_SPECS[86] if sm_version in (86, 89) else _ARCH_SPECS[87])


def _has_group_scale(layer: LayerConfig) -> bool:
    group_size = layer.input_scale_group_size or layer.weight_scale_group_size
    return group_size > 0 and not layer.use_fused_e8m0_scale


def _split_m_warp(block_m: int) -> tuple[int, int]:
    if block_m >= 64:
        aligned = round_up(block_m, 32)
        return aligned, aligned // 2
    return block_m, block_m


def _heavy_b(block_n: int, block_k: int, b_bits: int) -> bool:
    return (block_n * block_k * b_bits) >= 128 * 256 * 4


@dataclass
class _ProblemCtx:
    """Derived problem geometry and candidate collector shared across builders and ranking."""

    problem: TuningProblem
    cands: list[ScheduleCandidate] = field(default_factory=list)

    def __post_init__(self) -> None:
        layer = self.problem.layer_config
        self.layer = layer
        self.spec = _arch_spec(self.problem.device.sm_version)
        self.num_sms = self.problem.device.num_sms or current_device.sm_count
        self.half_wave = math.ceil(self.num_sms / 2)
        self.a_bits = layer.a_dtype.num_bits
        self.b_bits = layer.b_dtype.num_bits
        self.half_k = 512 // self.a_bits
        self.wide_k = 1024 // self.a_bits
        self.small_wn = 16 if self.a_bits == 4 else 32
        self.ws_gs = layer.weight_scale_group_size
        self.in_gs = layer.input_scale_group_size
        self.has_gs = _has_group_scale(layer)
        self.has_raw = self.a_bits == self.b_bits
        self.is_dense = self.problem.gemm_type == GemmType.DENSE
        self.use_sk = layer.shape_k > 1024
        self.is_heavy_g32 = 0 < self.ws_gs <= 32 and self.b_bits >= 4
        self.uses_a8_64k = (
            self.is_heavy_g32
            or (not self.spec.is_sm86 and 0 < self.ws_gs <= 64)
            or (self.spec.is_sm86 and self.b_bits == 8 and (self.is_dense or self.ws_gs <= 64))
        )
        self.sm80_a8_k256 = (
            not self.spec.is_sm86
            and self.has_gs
            and self.a_bits == 8
            and self.ws_gs >= 128
            and self.b_bits < 4
            and layer.shape_k % 256 == 0
        )

    def add(
        self,
        cid: str,
        blk: tuple[int, int, int],
        wrp: tuple[int, int, int],
        ctas: int = 1,
        sk: bool | None = None,
    ) -> None:
        cfg = {
            "block_shape": blk,
            "warp_shape": wrp,
            "use_stream_k": self.use_sk if sk is None else sk,
            "use_f16_accum": self.problem.use_f16_accum,
            "num_stages": 2,
            "num_ctas_per_sm": ctas,
        }
        self.cands.append(ScheduleCandidate.from_config(cid, cfg))


# ---------------------------------------------------------------------------
# Component 1: SM8x Integer MMA Register Budget Model
# ---------------------------------------------------------------------------


def estimate_sm8x_int_registers(
    layer_config: LayerConfig,
    block_shape: tuple[int, int, int],
    warp_shape: tuple[int, int, int],
    num_stages: int,
) -> int:
    """Estimate per-thread registers for SM8x integer MMA (calibrated on SM80/SM86 cubins)."""
    a_bits, b_bits = layer_config.a_dtype.num_bits, layer_config.b_dtype.num_bits
    warp_m, warp_n, warp_k = warp_shape
    ws_gs = layer_config.weight_scale_group_size
    has_gs = _has_group_scale(layer_config)
    has_wide_k = warp_k * a_bits >= 1024
    num_warps = math.prod(b // w for b, w in zip(block_shape, warp_shape, strict=True))

    # Group scales hold both INT32 inner and FP32 outer accumulators.
    acc_regs = ((warp_m * warp_n) // 32) * (2 if has_gs else 1)

    base_regs = 76 if has_gs else 88
    if has_wide_k:
        base_regs += 12 if has_gs else (24 if (warp_m >= 64 and warp_n >= 64) else 6)
    if a_bits == b_bits:
        base_regs += 8
    if layer_config.use_ldmatrix_dequant:
        base_regs += 12 if (a_bits == 8 and has_wide_k) else 6
    if num_warps <= 4:
        base_regs += 4

    # s=2 -> s>=3 adds pipelined prefetch state; deeper SM80 stages add ~2 regs/stage.
    stage_regs = ((14 if has_gs else 8) + (num_stages - 3) * 2) if num_stages >= 3 else 0

    is_sm80_family = not _arch_spec(layer_config.sm_version).is_sm86
    group_step_regs = 0
    if ws_gs > 0 and warp_k > ws_gs:
        groups = warp_k // ws_gs
        if a_bits == 4:
            group_step_regs = 36 * (groups - 1)
        elif ws_gs <= 32:
            if groups == 2:
                group_step_regs = 36 if is_sm80_family else 24
            else:
                group_step_regs = 52 if (is_sm80_family or b_bits >= 4) else 20

    zp_regs = 7 if layer_config.has_zero_point else 0
    in_gs_regs = 36 if layer_config.input_scale_group_size > 0 else 0
    return acc_regs + base_regs + stage_regs + group_step_regs + zp_regs + in_gs_regs


def exceeds_sm8x_register_budget(
    layer_config: LayerConfig,
    block_shape: tuple[int, int, int],
    warp_shape: tuple[int, int, int],
    num_stages: int,
    max_registers_per_thread: int = _MAX_REGS,
) -> bool:
    """Return True if the schedule is predicted to spill registers on SM8x."""
    a_bits, b_bits = layer_config.a_dtype.num_bits, layer_config.b_dtype.num_bits
    warp_m, warp_n, warp_k = warp_shape
    ws_gs = layer_config.weight_scale_group_size
    if _has_group_scale(layer_config) and warp_m * warp_n >= 4096:
        return True
    if a_bits == 4 and ws_gs > 0 and warp_k > ws_gs:
        return True
    is_sm80_family = not _arch_spec(layer_config.sm_version).is_sm86
    if a_bits == 8 and (is_sm80_family or b_bits >= 4) and 0 < ws_gs <= 32 and warp_k >= 128:
        return True
    est = estimate_sm8x_int_registers(layer_config, block_shape, warp_shape, num_stages)
    return est > max_registers_per_thread


# ---------------------------------------------------------------------------
# Component 2: Physics-Calibrated M-Tile Selector (Dense & Skewed MoE)
# ---------------------------------------------------------------------------


def select_sm8x_int_block_m(problem: TuningProblem, max_block_m: int) -> int:
    """Select M tile size for Dense or MoE SM8x integer MMA problems."""
    layer, shape_m = problem.layer_config, problem.shape_m
    if problem.gemm_type == GemmType.DENSE or not layer.num_experts:
        if shape_m <= max_block_m:
            return round_up(shape_m, 16)
        return min(range(16, max_block_m + 1, 16), key=lambda bm: (math.ceil(shape_m / bm), bm))

    tokens_per_expert = shape_m / layer.num_experts
    if tokens_per_expert <= 16.0:
        return 16

    candidate_ms = [bm for bm in (16, 32, 48, 64) if bm <= max_block_m]
    if max_block_m >= 128 and tokens_per_expert >= 192.0:
        candidate_ms.append(128)

    spec = _arch_spec(problem.device.sm_version)
    has_gs = _has_group_scale(layer)
    if layer.a_dtype.num_bits == 4:
        ridge_c = spec.ridge_a4 if (spec.is_sm86 or has_gs) else spec.ridge_a8_g0
    else:
        ridge_c = spec.ridge_a8_gs if has_gs else spec.ridge_a8_g0

    counts = DeviceHeuristics.get_expert_rows(
        layer, shape_m, problem.gemm_type, problem.expert_probability_cv
    )
    return min(
        candidate_ms,
        key=lambda bm: (float(((counts + bm - 1) // bm).sum(axis=1).mean()) * (bm + ridge_c), -bm),
    )


# ---------------------------------------------------------------------------
# Component 3: SMEM, Residency, and Pipeline-Stage Fitter
# ---------------------------------------------------------------------------


def _batch_invariant_k(layer: LayerConfig) -> int:
    a_bits = layer.a_dtype.num_bits
    half_k = 512 // a_bits
    group_size = layer.input_scale_group_size or layer.weight_scale_group_size
    return max(half_k, min(1024 // a_bits, group_size or half_k, layer.shape_k & -layer.shape_k))


def _align_geometry(problem: TuningProblem, cand: ScheduleCandidate) -> ScheduleCandidate:
    layer = problem.layer_config
    a_bits = layer.a_dtype.num_bits
    min_wk = 512 // a_bits
    bm, bn, bk = cand.block_shape
    wm, wn, wk = cand.warp_shape
    use_sk = cand.use_stream_k

    while bn > 64 and layer.shape_n % bn != 0:
        bn //= 2
        if wn > a_bits * 4 or wn > bn:
            wn = max(16, wn // 2)
    wn = min(wn, bn)

    if problem.use_batch_invariant:
        bk = wk = _batch_invariant_k(layer)
        use_sk = False
        num_wm = max(1, bm // wm)
        wm = round_up(wm, 16)
        bm = num_wm * wm
    else:
        while bk > min_wk and layer.shape_k % bk != 0:
            bk //= 2
        wk = max(min_wk, min(wk, bk))

    return cand.with_updates(
        block_shape=(bm, bn, bk), warp_shape=(wm, wn, wk), use_stream_k=use_sk and layer.shape_k > 1024
    )


def _max_stages(problem: TuningProblem, blk: tuple[int, int, int], use_sk: bool, ctas: int) -> int:
    layer = problem.layer_config
    spec = _arch_spec(problem.device.sm_version)
    max_s = spec.max_stages
    a_bits, b_bits = layer.a_dtype.num_bits, layer.b_dtype.num_bits
    bm, bn, bk = blk

    # Dual-group (in_gs > 0) spill relief: drop stages while keeping c=2 residency.
    if layer.input_scale_group_size > 0:
        if spec.is_sm86 and bm <= 64 and bn <= 128 and ctas >= 2:
            max_s = min(max_s, 2)
        elif problem.device.sm_version == 80 and a_bits == 8:
            max_s = min(max_s, 2 if b_bits == 8 else 3)

    is_short_k_heavy = (
        not use_sk
        and _has_group_scale(layer)
        and bm >= 48
        and (a_bits >= 8 or b_bits >= 4)
        and layer.shape_k // bk <= 6
    )
    return max(2, min(max_s, 3) if is_short_k_heavy else max_s)


def fit_sm8x_int_candidate(problem: TuningProblem, candidate: ScheduleCandidate) -> CandidateAnalysis | None:
    """Fit residency and stages into SMEM, preserving >= 8 warps/SM before dropping c=2 -> c=1."""
    aligned = _align_geometry(problem, candidate)
    for ctas in range(aligned.num_ctas_per_sm, 0, -1):
        for stages in range(_max_stages(problem, aligned.block_shape, aligned.use_stream_k, ctas), 1, -1):
            trial = aligned.with_updates(num_ctas_per_sm=ctas, num_stages=stages)
            analysis = analyze_candidate(problem, trial)
            if analysis.legal and analysis.smem_size * ctas <= problem.device.max_smem_size:
                return analysis
    return None


# ---------------------------------------------------------------------------
# Component 4: Unified Candidate Generation, Physical Cost Ranking & Output
# ---------------------------------------------------------------------------


def _build_batch_invariant(ctx: _ProblemCtx) -> None:
    tk = _batch_invariant_k(ctx.layer)
    bm64 = round_up(select_sm8x_int_block_m(ctx.problem, 64), 16)
    bm128 = round_up(select_sm8x_int_block_m(ctx.problem, 128), 16) if ctx.is_dense else bm64
    ctx.add("bi_64x128_c2", (bm64, 128, tk), (bm64, 32, tk), 2, sk=False)
    ctx.add("bi_64x256_c1", (bm64, 256, tk), (bm64, 32, tk), sk=False)
    ctx.add("bi_64x64_c2", (bm64, 64, tk), (bm64, ctx.small_wn, tk), 2, sk=False)
    if ctx.is_dense and bm128 >= 64:
        m128, wm128 = _split_m_warp(bm128)
        ctx.add("bi_128x128_c1", (m128, 128, tk), (wm128, 32, tk), sk=False)
        if not ctx.has_gs and ctx.has_raw:
            ctx.add("bi_128x256_raw_c1", (m128, 256, tk), (wm128, 64, tk), sk=False)
    ctx.add("bi_fallback_16x64", (16, 64, ctx.half_k), (16, ctx.small_wn, ctx.half_k), sk=False)


def _build_small_m(ctx: _ProblemCtx, compute_bound_m: float) -> None:
    is_mem = ctx.problem.shape_m < compute_bound_m
    est_m = ctx.problem.estimate_num_blocks_m(16)
    tiles_256 = est_m * (ctx.layer.shape_n // 256) if ctx.layer.shape_n >= 256 else 0
    tiles_128 = est_m * (ctx.layer.shape_n // 128) if ctx.layer.shape_n >= 128 else 0

    # Sparse decode grids (all Dense small-M or sparse MoE such as MoE8 M=1).
    if ctx.is_dense or tiles_128 < ctx.half_wave:
        sm80_a8_g128 = not ctx.spec.is_sm86 and ctx.has_gs and ctx.a_bits == 8 and ctx.ws_gs >= 128
        if sm80_a8_g128 and tiles_128 < ctx.num_sms:
            blk_k, wrp_k = (256, 128) if ctx.sm80_a8_k256 else (128, 64)
            ctx.add("sm80_small_m_a8_g128", (16, 64, blk_k), (16, 32, wrp_k))
        if ctx.is_dense:
            sm86_a4_gs = ctx.has_gs and ctx.a_bits == 4 and ctx.b_bits != 3
            sm86_a8_64k = ctx.has_gs and ctx.a_bits == 8 and (0 < ctx.ws_gs <= 32 or ctx.b_bits == 8)
            if tiles_128 >= ctx.num_sms and not ctx.spec.is_sm86:
                k80 = 64 if (ctx.a_bits == 8 and (not ctx.has_gs or ctx.ws_gs <= 64)) else 128
                ctx.add("sm80_small_m_wide_n_c2", (16, 128, k80), (16, 32, k80), 2)
            elif tiles_128 >= ctx.num_sms and ctx.spec.is_sm86 and sm86_a4_gs:
                ctx.add("sm86_small_m_a4_wide_n_c2", (16, 128, 128), (16, 32, 128), 2)
            elif tiles_128 >= ctx.num_sms and ctx.spec.is_sm86 and sm86_a8_64k:
                ctx.add("sm86_small_m_a8_wide_n_64k", (16, 128, 64), (16, 32, 64), 2)
            if tiles_256 >= ctx.half_wave and ctx.spec.is_sm86 and not sm86_a4_gs and not sm86_a8_64k:
                if ctx.has_raw and not ctx.has_gs:
                    ctx.add("sm86_small_m_wide_n_g0_raw", (16, 256, ctx.wide_k), (16, 64, ctx.half_k))
                else:
                    k_wn = ctx.half_k if (is_mem and _heavy_b(256, ctx.wide_k, ctx.b_bits)) else ctx.wide_k
                    ctx.add("sm86_small_m_wide_n_256", (16, 256, k_wn), (16, 32, k_wn))
        ctx.add("small_m_16x64_k256", (16, 64, 256), (16, ctx.small_wn, ctx.half_k))
        ctx.add("small_m_fallback_16x64", (16, 64, ctx.half_k), (16, ctx.small_wn, ctx.half_k))
        return

    # Saturated MoE small-M (e.g. MoE128 M=1..128 with BM=16).
    if ctx.has_gs:
        if ctx.a_bits == 4:
            if not ctx.spec.is_sm86 and tiles_128 < ctx.num_sms:
                ctx.add("sm80_moe_small_m_a4_64", (16, 64, 128), (16, 16, 128), 2)
            ctx.add("moe_small_m_a4_128_c2", (16, 128, 128), (16, 32, 128), 2)
        elif ctx.uses_a8_64k:
            if not ctx.spec.is_sm86 and tiles_128 < ctx.num_sms:
                ctx.add("sm80_moe_small_m_a8_g64_64", (16, 64, 128), (16, 32, 64), 2)
            ctx.add("moe_small_m_a8_64k_c2", (16, 128, 64), (16, 32, 64), 2)
        elif ctx.spec.is_sm86:
            if is_mem and _heavy_b(256, 128, ctx.b_bits):
                ctx.add("sm86_moe_small_m_a8_64k", (16, 256, 64), (16, 32, 64))
            ctx.add("sm86_moe_small_m_a8_128k", (16, 256, 128), (16, 32, 128))
            if ctx.in_gs > 0:
                ctx.add("sm86_moe_small_m_a8_in128_c2", (16, 128, 128), (16, 32, 128), 2)
        else:
            if tiles_128 < ctx.num_sms:
                blk_k, wrp_k = (256, 128) if ctx.sm80_a8_k256 else (128, 64)
                ctx.add("sm80_moe_small_m_a8_64", (16, 64, blk_k), (16, 32, wrp_k), 2)
            ctx.add("sm80_moe_small_m_a8_128_c2", (16, 128, 128), (16, 32, 128), 2)
    else:
        if not ctx.spec.is_sm86 and ctx.a_bits == 4 and ctx.layer.shape_k <= 1024:
            ctx.add("sm80_moe_small_m_g0_shortk_a4", (16, 128, 128), (16, 32, 128), 2, sk=False)
        elif ctx.spec.is_sm86 and ctx.has_raw:
            ctx.add("sm86_moe_small_m_g0_raw", (16, 256, ctx.wide_k), (16, 64, ctx.half_k))
        else:
            if not ctx.spec.is_sm86 and tiles_256 < ctx.half_wave:
                ctx.add("sm80_moe_small_m_g0_128", (16, 128, 128), (16, ctx.small_wn, ctx.half_k))
            k_ch = ctx.half_k if (is_mem and _heavy_b(256, ctx.wide_k, ctx.b_bits)) else ctx.wide_k
            ctx.add("moe_small_m_g0_256", (16, 256, k_ch), (16, 32, k_ch))

    ctx.add("small_m_fallback_16x64", (16, 64, ctx.half_k), (16, ctx.small_wn, ctx.half_k))


def _build_group_scale(ctx: _ProblemCtx) -> None:
    bm64 = select_sm8x_int_block_m(ctx.problem, 64)
    bm128 = select_sm8x_int_block_m(ctx.problem, 128) if ctx.is_dense else bm64
    m128, wm128 = _split_m_warp(bm128)
    est64, est128 = ctx.problem.estimate_num_blocks_m(bm64), ctx.problem.estimate_num_blocks_m(m128)
    n = ctx.layer.shape_n

    if ctx.a_bits == 4:
        if ctx.is_dense and bm128 >= 64:
            if est128 * (n // 128) < ctx.half_wave:
                ctx.add("a4_gs_dense_128x64_c1", (m128, 64, 128), (wm128, 16, 128))
            ctx.add("a4_gs_dense_128x128_c1", (m128, 128, 128), (wm128, 32, 128))
        if ctx.is_dense and est64 * (n // 128) < ctx.num_sms:
            ctx.add("a4_gs_dense_64x64_c2", (bm64, 64, 128), (bm64, 16, 128), 2)
        ctx.add("a4_gs_64x128_c2", (bm64, 128, 128), (bm64, 32, 128), 2)
        # SM86/SM89 W3A4 Dense without dual-group keeps its wide-N unpack schedule.
        if ctx.spec.is_sm86 and ctx.is_dense and ctx.b_bits == 3 and ctx.in_gs == 0:
            if est64 * (n // 256) < ctx.half_wave:
                ctx.add("sm86_w3a4_dense_64x128_c1", (bm64, 128, 128), (bm64, 16, 128))
            else:
                ctx.add("sm86_w3a4_dense_64x256_k256", (bm64, 256, 256), (bm64, 32, 256))
    elif ctx.uses_a8_64k:
        if ctx.spec.is_sm86 and ctx.is_dense and bm128 >= 64 and (ctx.is_heavy_g32 or ctx.b_bits == 8):
            if est128 * (n // 128) < ctx.half_wave:
                ctx.add("a8_gs64_dense_128x64_c1", (m128, 64, 128), (wm128, 32, 64))
            ctx.add("a8_gs64_dense_128x128_c1", (m128, 128, 64), (wm128, 32, 64))
        if ctx.is_dense and est64 * (n // 128) < ctx.num_sms:
            ctx.add("a8_gs64_dense_64x64_k128_c2", (bm64, 64, 128), (bm64, 32, 64), 2)
        ctx.add("a8_gs64_64x128_c2", (bm64, 128, 64), (bm64, 32, 64), 2)
    else:
        if ctx.is_dense and ctx.spec.is_sm86 and est64 * (n // 256) < ctx.half_wave:
            if ctx.ws_gs <= 64:
                ctx.add("sm86_a8_gs64_dense_64x128_k128", (bm64, 128, 128), (bm64, 32, 64))
            else:
                ctx.add("sm86_a8_gs_dense_64x128_k256", (bm64, 128, 256), (bm64, 32, 128))
        elif ctx.is_dense and not ctx.spec.is_sm86 and est64 * (n // 128) < ctx.num_sms:
            if ctx.b_bits == 8 and bm64 % 32 == 0:
                ctx.add("sm80_w8a8_gs_dense_64x64_c2", (bm64, 64, 128), (bm64 // 2, 32, 128), 2)
            else:
                ctx.add("sm80_a8_gs_dense_64x64_k256_c2", (bm64, 64, 256), (bm64, 32, 128), 2)
        ctx.add("a8_gs_64x128_k128_c2", (bm64, 128, 128), (bm64, 32, 128), 2)
        ctx.add("a8_gs_64x256_k128_c1", (bm64, 256, 128), (bm64, 32, 128))

    ctx.add("gs_fallback_64x64", (bm64, 64, ctx.half_k), (bm64, ctx.small_wn, ctx.half_k))


def _build_g0(ctx: _ProblemCtx) -> None:
    bm64 = select_sm8x_int_block_m(ctx.problem, 64)
    allow_128 = ctx.is_dense or (ctx.spec.is_sm86 and ctx.has_raw)
    bm128 = select_sm8x_int_block_m(ctx.problem, 128) if allow_128 else bm64
    m128, wm128 = _split_m_warp(bm128)
    est128 = ctx.problem.estimate_num_blocks_m(m128)
    n = ctx.layer.shape_n

    if ctx.is_dense:
        if ctx.has_raw:
            if est128 * (n // 256) < ctx.half_wave:
                ctx.add("g0_raw_dense_128x64_c1", (m128, 64, 128), (wm128, ctx.small_wn, ctx.half_k))
            elif not ctx.spec.is_sm86 and est128 * (n // 256) < 2 * ctx.num_sms:
                ctx.add("sm80_g0_raw_dense_128x128_widek", (m128, 128, ctx.wide_k), (wm128, 32, ctx.wide_k))
            ctx.add("g0_raw_dense_128x256_halfk", (m128, 256, ctx.half_k), (wm128, 64, ctx.half_k))
        elif ctx.spec.is_sm86:
            if est128 * (n // 256) < ctx.half_wave:
                ctx.add("sm86_g0_mixed_dense_128x64", (bm128, 64, 256), (bm128, ctx.small_wn, ctx.half_k))
            if ctx.layer.use_ldmatrix_dequant:
                ctx.add("sm86_g0_ldmatrix_dense_64x256", (bm64, 256, ctx.wide_k), (bm64, 32, ctx.wide_k))
            else:
                ctx.add("sm86_g0_mixed_dense_128x256", (bm128, 256, ctx.wide_k), (bm128, 32, ctx.wide_k))
        else:
            if est128 * (n // 128) < ctx.half_wave:
                ctx.add("sm80_g0_mixed_dense_128x64", (m128, 64, 128), (wm128, ctx.small_wn, ctx.half_k))
            tiles = math.ceil(ctx.problem.shape_m / m128) * (n // 128)
            waves = math.ceil(tiles / ctx.num_sms)
            high_util = waves >= 4 and (tiles / (waves * ctx.num_sms)) >= 0.92
            no_sk = ctx.problem.device.sm_version == 80 and high_util
            blk, wrp = (m128, 128, ctx.wide_k), (wm128, 32, ctx.wide_k)
            ctx.add("sm80_g0_mixed_dense_128x128_widek", blk, wrp, sk=ctx.use_sk and not no_sk)
    else:
        if not ctx.spec.is_sm86 and ctx.a_bits == 4 and ctx.layer.shape_k <= 1024:
            ctx.add("sm80_g0_moe_shortk_a4_c2", (bm64, 128, 128), (bm64, 32, 128), 2, sk=False)
        if ctx.spec.is_sm86 and ctx.has_raw:
            # Keep 8 warps/CTA: 128x128 wide-K at BM=128 (R=181, s=3), else 256-N half-K.
            if bm128 == 128:
                ctx.add("sm86_g0_raw_moe_halfk", (128, 128, ctx.wide_k), (64, 32, ctx.wide_k))
            else:
                wrp = (bm128 // 2, 64, ctx.half_k) if bm128 == 64 else (bm128, 32, ctx.half_k)
                ctx.add("sm86_g0_raw_moe_halfk", (bm128, 256, ctx.half_k), wrp)
        ctx.add("g0_moe_64x256_widek", (bm64, 256, ctx.wide_k), (bm64, 32, ctx.wide_k))

    ctx.add("g0_fallback_64x64", (bm64, 64, ctx.half_k), (bm64, ctx.small_wn, ctx.half_k))


def _score_candidate(ctx: _ProblemCtx, analysis: CandidateAnalysis, family: str) -> tuple[Any, ...]:
    """Lower tuple is better: explicit physics hierarchy shared across SM80/SM86."""
    c = analysis.candidate
    bm, bn, bk = c.block_shape
    group_size = ctx.in_gs or ctx.ws_gs
    est_regs = estimate_sm8x_int_registers(ctx.layer, c.block_shape, c.warp_shape, c.num_stages)
    spill = int(exceeds_sm8x_register_budget(ctx.layer, c.block_shape, c.warp_shape, c.num_stages))
    under_w = int((analysis.num_math_threads // 32) * c.num_ctas_per_sm < _MIN_WARPS_PER_SM)
    two_s = int(c.num_stages < 3)
    fb = int("fallback" in c.candidate_id)
    low_t = int(analysis.num_output_tiles < math.ceil(ctx.num_sms * c.num_ctas_per_sm / 2))

    if family == "sm8x_int_batch_invariant":
        miss_gk = int(ctx.has_gs and bk < min(group_size, ctx.wide_k))
        w = analysis.waves or 1
        return (
            fb,
            spill,
            miss_gk,
            under_w,
            w,
            -c.num_ctas_per_sm,
            -(bm * bn),
            bm + bn,
            -c.num_stages,
            est_regs,
        )

    if family == "sm8x_int_small_m":
        sm80_a8_match = (bk == 256 and c.warp_shape[2] == 128) if ctx.sm80_a8_k256 else (bk == 128)
        is_sm80_a8 = (
            not ctx.spec.is_sm86 and ctx.has_gs and ctx.a_bits == 8 and ctx.ws_gs >= 128 and sm80_a8_match
        )
        sm80_a8 = int(not is_sm80_a8)
        wide_n = int("wide_n" not in c.candidate_id)
        uw = int(ctx.spec.is_sm86 and under_w)
        return (fb, spill, sm80_a8, wide_n, uw, two_s, -c.num_stages, -c.num_ctas_per_sm, est_regs)

    if family == "sm8x_int_group_scale":
        if ctx.spec.is_sm86 and ctx.is_dense and ctx.a_bits == 4 and ctx.b_bits == 3 and ctx.in_gs == 0:
            if c.candidate_id.startswith("sm86_w3a4_dense_"):
                return (-1, 0, 0, 0, 0, 0, 0, 0, 0)
        allow_sub = ctx.is_heavy_g32 or (ctx.spec.is_sm86 and ctx.b_bits == 8 and ctx.is_dense)
        sub_gk = int(ctx.has_gs and bk < min(group_size, ctx.wide_k) and not allow_sub)
        pref_128 = ctx.spec.is_sm86 and ctx.is_dense and ctx.in_gs == 0 and (ctx.has_raw or ctx.is_heavy_g32)
        is_sm86_a8_wide = (
            ctx.spec.is_sm86
            and ctx.a_bits == 8
            and ctx.b_bits < 8
            and not ctx.is_heavy_g32
            and ctx.in_gs == 0
        )
        is_sm86_w8_moe = ctx.spec.is_sm86 and ctx.b_bits == 8 and ctx.ws_gs >= 128 and not ctx.is_dense
        if pref_128:
            tpref = 0 if (bm == 128 and bn == 128) else (1 if bm == 128 else 2)
        elif is_sm86_a8_wide:
            m128_split = c.candidate_id in ("sm86_a8_gs_dense_64x128_k256", "sm86_a8_gs64_dense_64x128_k128")
            tpref = int(not (bn == 256 or m128_split))
        elif is_sm86_w8_moe:
            tpref = int(bn != 256)
        else:
            tpref = int(c.num_ctas_per_sm < 2)
        return (0, fb, spill, sub_gk, under_w, low_t, tpref, two_s, -c.num_stages, est_regs)

    # Family: sm8x_int_g0
    p1 = int(c.candidate_id != "sm80_g0_moe_shortk_a4_c2")
    p2 = int(c.candidate_id != "sm80_g0_raw_dense_128x128_widek")
    p3 = int(c.candidate_id != "sm86_g0_raw_moe_halfk")
    sm80_spill = int(not ctx.spec.is_sm86 and spill)
    return (fb, p1, p2, p3, under_w, low_t, sm80_spill, -c.num_stages, -(bm * bn), est_regs)


def select_sm8x_int_schedule(problem: TuningProblem) -> TuningDecision:
    """Select an optimal SM8x integer MMA schedule and return its TuningDecision."""
    ctx = _ProblemCtx(problem)
    if problem.use_batch_invariant:
        family = "sm8x_int_batch_invariant"
        _build_batch_invariant(ctx)
    elif select_sm8x_int_block_m(problem, 64) <= 16:
        family = "sm8x_int_small_m"
        _build_small_m(ctx, _estimate_compute_bound_threshold(ctx.layer, problem.use_f16_accum))
    elif ctx.has_gs:
        family = "sm8x_int_group_scale"
        _build_group_scale(ctx)
    else:
        family = "sm8x_int_g0"
        _build_g0(ctx)

    fitted: list[CandidateAnalysis] = []
    seen: set[tuple[Any, ...]] = set()
    for proposal in ctx.cands:
        analysis = fit_sm8x_int_candidate(problem, proposal)
        if analysis is None:
            continue
        c = analysis.candidate
        key = (c.block_shape, c.warp_shape, c.num_stages, c.num_ctas_per_sm, c.use_stream_k)
        if key not in seen:
            seen.add(key)
            fitted.append(analysis)

    if not fitted:
        shape = (problem.shape_m, ctx.layer.shape_n, ctx.layer.shape_k)
        raise ValueError(
            f"no legal SM8x integer MMA schedule for sm{problem.device.sm_version} "
            f"{ctx.layer.a_dtype}/{ctx.layer.b_dtype} shape={shape}"
        )

    best = min(fitted, key=lambda a: _score_candidate(ctx, a, family))
    c = best.candidate
    est_regs = estimate_sm8x_int_registers(ctx.layer, c.block_shape, c.warp_shape, c.num_stages)
    warps_per_sm = (best.num_math_threads // 32) * c.num_ctas_per_sm
    reason = (
        f"{family}: selected {c.candidate_id} block={c.block_shape} warp={c.warp_shape} "
        f"s={c.num_stages} c={c.num_ctas_per_sm} warps/SM={warps_per_sm} "
        f"est_regs={est_regs} smem={best.smem_size}"
    )
    return TuningDecision(problem=problem, family=family, selected=c, considered=tuple(fitted), reason=reason)


def finalize_sm8x_int_config(decision: TuningDecision) -> dict[str, Any]:
    """Materialize a complete runtime tuning config dict from a TuningDecision."""
    problem, layer, cand = decision.problem, decision.problem.layer_config, decision.selected
    bm, bn, _ = cand.block_shape
    num_sms = problem.device.num_sms or current_device.sm_count
    if not cand.use_stream_k:
        if problem.gemm_type == GemmType.DENSE:
            max_bm = math.ceil(problem.shape_m / bm)
        else:
            max_bm = min(problem.shape_m, math.ceil(problem.shape_m / bm) + layer.num_experts - 1)
        num_sms = min(num_sms, math.ceil((layer.shape_n // bn) * max_bm / cand.num_ctas_per_sm))
    return {
        "block_shape": cand.block_shape,
        "warp_shape": cand.warp_shape,
        "use_stream_k": cand.use_stream_k,
        "use_f16_accum": problem.use_f16_accum,
        "num_sms": num_sms,
        "num_stages": cand.num_stages,
        "num_ctas_per_sm": cand.num_ctas_per_sm,
        "output_chunk_rows": 0,
        "use_pdl": False,
    }
