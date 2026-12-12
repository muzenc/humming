import dataclasses
import math

import pytest

from humming import dtypes
from humming.config import GemmType, LayerConfig
from humming.device import DeviceInfo
from humming.tune.base import DeviceHeuristics
from humming.tune.candidate import (
    DeviceProfile,
    ScheduleCandidate,
    TuningDecision,
    TuningProblem,
    analyze_candidate,
)
from humming.tune.sm8x import Sm80Heuristics, Sm86Heuristics, Sm87Heuristics, Sm89Heuristics
from humming.tune.sm8x_policies import (
    estimate_sm8x_int_registers,
    exceeds_sm8x_register_budget,
    select_sm8x_int_block_m,
)
from humming.utils.smem import estimate_smem_size_layer


@pytest.fixture(autouse=True)
def _mock_rtx3080_device(monkeypatch):
    tensorcore_tops = {
        "float16": 61.1,
        "bfloat16": 61.1,
        "int8": 244.4,
        "int4": 488.8,
        "float8e4m3": 122.2,
        "float8e5m2": 122.2,
    }
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 68))
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: 86))
    monkeypatch.setattr(DeviceInfo, "memory_bandwidth_gbps", property(lambda self: 760.0))
    monkeypatch.setattr(DeviceInfo, "tensorcore_tops", property(lambda self: tensorcore_tops))


@pytest.mark.parametrize(
    "heuristics_cls,a_dtype,b_dtype",
    [
        (heuristics_cls, a_dtype, b_dtype)
        for heuristics_cls in (Sm86Heuristics, Sm89Heuristics)
        for a_dtype in (dtypes.float16, dtypes.bfloat16)
        for b_dtype in (dtypes.int8, dtypes.float8e4m3, dtypes.int4)
    ]
    + [
        (Sm89Heuristics, dtypes.float8e4m3, dtypes.float8e5m2),
        (Sm89Heuristics, dtypes.float8e5m2, dtypes.float8e4m3),
        (Sm89Heuristics, dtypes.float8e5m2, dtypes.uint5),
    ],
)
@pytest.mark.parametrize("weight_scale_group_size", [0, 32, 128])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("shape_m", [1, 1024, 16384])
def test_config_fits_in_smem(heuristics_cls, a_dtype, b_dtype, weight_scale_group_size, has_bias, shape_m):
    param_dtype = a_dtype if a_dtype.num_bits == 16 else dtypes.bfloat16
    layer_config = LayerConfig(
        sm_version=heuristics_cls.sm_version,
        shape_n=4096,
        shape_k=4096,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        c_dtype=param_dtype,
        bs_dtype=param_dtype,
        weight_scale_group_size=weight_scale_group_size,
        has_bias=has_bias,
    )

    config = heuristics_cls.get_config(layer_config, shape_m=shape_m, gemm_type=GemmType.DENSE)

    smem_size = estimate_smem_size_layer(
        layer_config,
        config["block_shape"],
        GemmType.DENSE,
        config["num_stages"],
    )
    assert smem_size * config["num_ctas_per_sm"] <= heuristics_cls.max_smem_size
    if a_dtype.num_bits == b_dtype.num_bits == 8:
        same_type_layer = dataclasses.replace(layer_config, b_dtype=a_dtype)
        same_type_config = heuristics_cls.get_config(same_type_layer, shape_m, gemm_type=GemmType.DENSE)
        assert config == same_type_config


@pytest.fixture
def _mock_a100_device(monkeypatch):
    tensorcore_tops = {"float16": 312.0, "bfloat16": 312.0, "int8": 624.0, "int4": 1248.0}
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: 108))
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: 80))
    monkeypatch.setattr(DeviceInfo, "memory_bandwidth_gbps", property(lambda self: 2039.0))
    monkeypatch.setattr(DeviceInfo, "tensorcore_tops", property(lambda self: tensorcore_tops))


def _w4a16_layer_config(shape_n, shape_k, b_dtype=dtypes.uint4, sm_version=80):
    return LayerConfig(
        sm_version=sm_version,
        shape_n=shape_n,
        shape_k=shape_k,
        a_dtype=dtypes.bfloat16,
        b_dtype=b_dtype,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=128,
    )


def _without_evict_hint(config):
    # evict_weights_first is set by Sm80Heuristics.get_config on top of the tile choice.
    return {name: value for name, value in config.items() if name != "evict_weights_first"}


def _assert_legal_on_a100(layer_config, shape_m, config):
    device = DeviceProfile(
        name="A100", sm_version=80, num_sms=108, max_smem_size=Sm80Heuristics.max_smem_size
    )
    problem = TuningProblem(
        layer_config=layer_config, shape_m=shape_m, gemm_type=GemmType.DENSE, device=device
    )
    schedule_fields = ("block_shape", "warp_shape", "use_stream_k", "num_stages", "num_ctas_per_sm")
    candidate = ScheduleCandidate.from_config("decode", {name: config[name] for name in schedule_fields})
    analysis = analyze_candidate(problem, candidate)
    assert analysis.legal, analysis.rejection_reasons


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize(
    "shape_n,shape_k,shape_m",
    [
        (6144, 4096, 1),
        (4096, 4096, 8),
        (24576, 4096, 16),
        (5120, 5120, 16),
        (6144, 4096, 32),
        (2560, 4096, 4),
    ],
)
def test_sm80_decode_uses_one_wave_data_parallel_tiles(shape_n, shape_k, shape_m):
    layer_config = _w4a16_layer_config(shape_n, shape_k)

    config = Sm80Heuristics.get_config(layer_config, shape_m=shape_m, gemm_type=GemmType.DENSE)

    block_m, block_n, _ = config["block_shape"]
    num_tiles = shape_n // block_n
    assert not config["use_stream_k"]
    assert block_m >= min(shape_m, 8) and block_m <= 32
    assert block_n in (64, 128)
    assert num_tiles <= config["num_sms"] * config["num_ctas_per_sm"] <= 108 * config["num_ctas_per_sm"]
    _assert_legal_on_a100(layer_config, shape_m, config)
    smem_size = estimate_smem_size_layer(
        layer_config,
        config["block_shape"],
        GemmType.DENSE,
        config["num_stages"],
        warp_shape=config["warp_shape"],
    )
    assert smem_size * config["num_ctas_per_sm"] <= Sm80Heuristics.max_smem_size


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize(
    "shape_n,shape_k,shape_m,b_dtype,kwargs",
    [
        (4096, 12288, 1, dtypes.uint4, {}),
        (6144, 4096, 64, dtypes.uint4, {}),
        (5120, 5120, 32, dtypes.uint4, {}),
        (2560, 4096, 32, dtypes.uint4, {}),
        (28672, 4096, 1, dtypes.uint4, {}),
        (4096, 4096, 1, dtypes.int8, {}),
        (4096, 4096, 1, dtypes.uint4, {"use_batch_invariant": True}),
        (4096, 4096, 1, dtypes.uint4, {"use_f16_accum": True}),
    ],
)
def test_sm80_keeps_heuristic_outside_decode_range(shape_n, shape_k, shape_m, b_dtype, kwargs):
    layer_config = _w4a16_layer_config(shape_n, shape_k, b_dtype)

    config = Sm80Heuristics.get_config(layer_config, shape_m=shape_m, gemm_type=GemmType.DENSE, **kwargs)
    base_config = DeviceHeuristics.get_config.__func__(
        Sm80Heuristics, layer_config, shape_m, gemm_type=GemmType.DENSE, **kwargs
    )
    assert _without_evict_hint(config) == base_config


@pytest.mark.usefixtures("_mock_a100_device")
def test_sm87_keeps_heuristic():
    layer_config = _w4a16_layer_config(6144, 4096, sm_version=87)

    config = Sm87Heuristics.get_config(layer_config, shape_m=1, gemm_type=GemmType.DENSE)
    base_config = DeviceHeuristics.get_config.__func__(
        Sm87Heuristics, layer_config, 1, gemm_type=GemmType.DENSE
    )
    assert _without_evict_hint(config) == base_config


@pytest.mark.usefixtures("_mock_a100_device")
def test_sm80_interval_table_uses_data_parallel_tiles_for_decode():
    layer_config = _w4a16_layer_config(6144, 4096)

    intervals = Sm80Heuristics.get_configs(layer_config, gemm_type=GemmType.DENSE)

    decode_intervals = [config for _, max_shape_m, config in intervals if max_shape_m <= 32]
    larger_intervals = [config for min_shape_m, _, config in intervals if 32 <= min_shape_m < 4096]
    assert decode_intervals and not any(config["use_stream_k"] for config in decode_intervals)
    assert larger_intervals and all(config["use_stream_k"] for config in larger_intervals)


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize(
    "num_sms,shape_n,expected_block_n",
    [(108, 6208, 64), (74, 9536, None), (74, 19008, None), (108, 13888, None), (108, 27712, None)],
)
def test_sm80_decode_uses_only_block_n_dividing_n(monkeypatch, num_sms, shape_n, expected_block_n):
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: num_sms))
    layer_config = _w4a16_layer_config(shape_n, 4096)

    config = Sm80Heuristics.get_config(layer_config, shape_m=1, gemm_type=GemmType.DENSE)

    base_config = DeviceHeuristics.get_config.__func__(
        Sm80Heuristics, layer_config, 1, gemm_type=GemmType.DENSE
    )
    if expected_block_n is None:
        assert _without_evict_hint(config) == base_config
        return
    assert not config["use_stream_k"] and config["block_shape"][1] == expected_block_n
    assert config["num_sms"] * config["num_ctas_per_sm"] >= shape_n // expected_block_n


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize("heuristics_cls,sm_version", [(Sm80Heuristics, 80), (Sm87Heuristics, 87)])
@pytest.mark.parametrize(
    "shape_n,shape_k,shape_m,should_evict",
    [
        (6144, 4096, 1, True),  # SM80 decode tile
        (4096, 12288, 1, True),  # long K keeps the default heuristic
        (6144, 4096, 4096, False),
    ],
)
def test_sm8x_dense_evicts_weights_when_one_m_block(
    heuristics_cls, sm_version, shape_n, shape_k, shape_m, should_evict
):
    layer_config = _w4a16_layer_config(shape_n, shape_k, sm_version=sm_version)

    config = heuristics_cls.get_config(layer_config, shape_m=shape_m, gemm_type=GemmType.DENSE)

    assert config["evict_weights_first"] == should_evict
    assert (shape_m <= config["block_shape"][0]) == should_evict


_SM8X_INT_PROFILES = [
    (
        Sm80Heuristics,
        80,
        108,
        2039.0,
        {"float16": 312.0, "bfloat16": 312.0, "int8": 624.0, "int4": 1248.0},
    ),
    (
        Sm86Heuristics,
        86,
        82,
        936.0,
        {"float16": 71.0, "bfloat16": 71.0, "int8": 284.0, "int4": 568.0},
    ),
    (
        Sm87Heuristics,
        87,
        16,
        204.8,
        {"float16": 34.0, "bfloat16": 34.0, "int8": 136.0, "int4": 272.0},
    ),
    (
        Sm89Heuristics,
        89,
        128,
        1008.0,
        {
            "float16": 165.0,
            "bfloat16": 165.0,
            "int8": 660.0,
            "int4": 1320.0,
            "float8e4m3": 330.0,
            "float8e5m2": 330.0,
        },
    ),
]

_SM8X_INT_DTYPE_PAIRS = [
    (dtypes.int4, dtypes.uint2),
    (dtypes.int4, dtypes.uint3),
    (dtypes.int4, dtypes.int4),
    (dtypes.int8, dtypes.uint2),
    (dtypes.int8, dtypes.uint3),
    (dtypes.int8, dtypes.uint4),
    (dtypes.int8, dtypes.int8),
]


def _patch_device_profile(monkeypatch, sm_version, sm_count, bandwidth, tensorcore_tops):
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: sm_version))
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: sm_count))
    monkeypatch.setattr(DeviceInfo, "memory_bandwidth_gbps", property(lambda self: bandwidth))
    monkeypatch.setattr(DeviceInfo, "tensorcore_tops", property(lambda self: tensorcore_tops))


def _int_layer_config(
    sm_version,
    shape_n,
    shape_k,
    a_dtype,
    b_dtype,
    *,
    group_size=128,
    input_scale_group_size=0,
    has_zero_point=False,
    num_experts=0,
):
    return LayerConfig(
        sm_version=sm_version,
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=group_size,
        input_scale_group_size=input_scale_group_size,
        has_zero_point=has_zero_point,
    )


def _total_warps(config):
    warps_per_cta = math.prod(
        b // w for b, w in zip(config["block_shape"], config["warp_shape"], strict=True)
    )
    return warps_per_cta * config["num_ctas_per_sm"]


@pytest.mark.parametrize("heuristics_cls,sm_version,sm_count,bandwidth,tops", _SM8X_INT_PROFILES[:2])
def test_sm8x_int_policy_returns_legal_decision_without_calling_base(
    monkeypatch, heuristics_cls, sm_version, sm_count, bandwidth, tops
):
    _patch_device_profile(monkeypatch, sm_version, sm_count, bandwidth, tops)
    layer_config = _int_layer_config(sm_version, 4096, 4096, dtypes.int4, dtypes.int4, group_size=128)

    decision = heuristics_cls._get_candidate_decision(layer_config, shape_m=1024, gemm_type=GemmType.DENSE)
    assert isinstance(decision, TuningDecision)
    assert decision.selected_analysis.legal
    assert decision.considered and decision.reason

    def _fail_base(*args, **kwargs):
        raise AssertionError("SM8x integer MMA must route through sm8x_policies, not DeviceHeuristics")

    monkeypatch.setattr(DeviceHeuristics, "get_config", classmethod(_fail_base))
    config = heuristics_cls.get_config(layer_config, shape_m=1024, gemm_type=GemmType.DENSE)
    assert config["block_shape"] == decision.selected.block_shape


def test_sm8x_register_budget_model():
    w4a4_g0 = _int_layer_config(86, 4096, 4096, dtypes.int4, dtypes.int4, group_size=0)
    w4a4_g128 = _int_layer_config(86, 4096, 4096, dtypes.int4, dtypes.int4, group_size=128)
    w4a4_zp = _int_layer_config(86, 4096, 4096, dtypes.int4, dtypes.int4, group_size=128, has_zero_point=True)
    w4a4_in128 = _int_layer_config(
        86, 4096, 4096, dtypes.int4, dtypes.int4, group_size=128, input_scale_group_size=128
    )
    w4a8_g32 = _int_layer_config(86, 4096, 4096, dtypes.int8, dtypes.uint4, group_size=32)
    w2a8_g32_sm86 = _int_layer_config(86, 4096, 4096, dtypes.int8, dtypes.uint2, group_size=32)
    w4a4_g0_sm80 = _int_layer_config(80, 4096, 4096, dtypes.int4, dtypes.int4, group_size=0)
    w8a8_g0_sm80 = _int_layer_config(80, 4096, 4096, dtypes.int8, dtypes.int8, group_size=0)
    w2a8_g32_sm80 = _int_layer_config(80, 4096, 4096, dtypes.int8, dtypes.uint2, group_size=32)

    assert not exceeds_sm8x_register_budget(w4a4_g0, (128, 256, 128), (64, 64, 128), 3)
    assert exceeds_sm8x_register_budget(w4a4_g0_sm80, (128, 256, 256), (64, 64, 256), 3)
    assert exceeds_sm8x_register_budget(w8a8_g0_sm80, (128, 256, 128), (64, 64, 128), 3)
    assert exceeds_sm8x_register_budget(w4a4_g128, (128, 256, 128), (64, 64, 128), 3)
    assert exceeds_sm8x_register_budget(w4a4_g128, (64, 256, 256), (64, 32, 256), 2)
    assert not exceeds_sm8x_register_budget(w4a4_g128, (128, 128, 128), (64, 32, 128), 3)
    assert estimate_sm8x_int_registers(
        w4a4_zp, (128, 128, 128), (64, 32, 128), 3
    ) > estimate_sm8x_int_registers(w4a4_g128, (128, 128, 128), (64, 32, 128), 3)
    assert exceeds_sm8x_register_budget(w4a4_in128, (64, 128, 128), (64, 32, 128), 3)
    assert not exceeds_sm8x_register_budget(w4a4_in128, (64, 128, 128), (64, 32, 128), 2)
    assert exceeds_sm8x_register_budget(w4a8_g32, (64, 256, 128), (64, 32, 128), 3)
    assert not exceeds_sm8x_register_budget(w4a8_g32, (128, 128, 64), (64, 32, 64), 3)
    assert not exceeds_sm8x_register_budget(w2a8_g32_sm86, (64, 256, 128), (64, 32, 128), 3)
    assert exceeds_sm8x_register_budget(w2a8_g32_sm80, (64, 256, 128), (64, 32, 128), 3)
    assert exceeds_sm8x_register_budget(w2a8_g32_sm80, (64, 128, 64), (64, 32, 64), 5)
    assert not exceeds_sm8x_register_budget(w2a8_g32_sm80, (48, 128, 64), (48, 32, 64), 5)


@pytest.mark.parametrize("heuristics_cls,sm_version,sm_count,bandwidth,tops", _SM8X_INT_PROFILES)
@pytest.mark.parametrize("a_dtype,b_dtype", _SM8X_INT_DTYPE_PAIRS)
@pytest.mark.parametrize("weight_scale_group_size", [0, 32, 64, 128])
@pytest.mark.parametrize(
    "shape_n,shape_k,num_experts,gemm_type,shape_m",
    [
        (4096, 4096, 0, GemmType.DENSE, 1),
        (4096, 4096, 0, GemmType.DENSE, 128),
        (4096, 4096, 0, GemmType.DENSE, 1024),
        (4096, 1088, 0, GemmType.DENSE, 1024),
        (1536, 2048, 128, GemmType.GROUPED_CONTIGUOUS, 8),
        (1536, 2048, 128, GemmType.GROUPED_CONTIGUOUS, 8192),
        (2048, 768, 128, GemmType.INDEXED, 8192),
        (1536, 2048, 512, GemmType.GROUPED_CONTIGUOUS, 32768),
    ],
)
def test_sm8x_int_mma_policies_are_legal_and_fit_in_smem(
    monkeypatch,
    heuristics_cls,
    sm_version,
    sm_count,
    bandwidth,
    tops,
    a_dtype,
    b_dtype,
    weight_scale_group_size,
    shape_n,
    shape_k,
    num_experts,
    gemm_type,
    shape_m,
):
    if weight_scale_group_size == 32 and a_dtype == dtypes.int4:
        pytest.skip("A4 requires weight_scale_group_size >= 64")
    if a_dtype == dtypes.int4 and shape_k % 128 != 0:
        pytest.skip("A4 requires shape_k divisible by 128")
    if weight_scale_group_size > 0 and shape_k % weight_scale_group_size != 0:
        pytest.skip("shape_k must divide by weight_scale_group_size")

    _patch_device_profile(monkeypatch, sm_version, sm_count, bandwidth, tops)
    layer_config = _int_layer_config(
        sm_version,
        shape_n,
        shape_k,
        a_dtype,
        b_dtype,
        group_size=weight_scale_group_size,
        num_experts=num_experts,
    )

    config = heuristics_cls.get_config(layer_config, shape_m=shape_m, gemm_type=gemm_type)
    smem_size = estimate_smem_size_layer(
        layer_config,
        config["block_shape"],
        gemm_type,
        config["num_stages"],
        warp_shape=config["warp_shape"],
    )
    assert smem_size * config["num_ctas_per_sm"] <= heuristics_cls.max_smem_size

    problem = heuristics_cls._make_problem(
        layer_config, shape_m, False, False, gemm_type, include_grid_size=True
    )
    fields = ("block_shape", "warp_shape", "use_stream_k", "num_stages", "num_ctas_per_sm")
    candidate = ScheduleCandidate.from_config("check", {name: config[name] for name in fields})
    analysis = analyze_candidate(problem, candidate)
    assert analysis.legal, analysis.rejection_reasons


@pytest.mark.parametrize(
    "heuristics_cls,sm_version,sm_count,bandwidth,tops", [_SM8X_INT_PROFILES[1], _SM8X_INT_PROFILES[3]]
)
def test_sm86_sm89_group_scale_and_small_m_policies(
    monkeypatch, heuristics_cls, sm_version, sm_count, bandwidth, tops
):
    _patch_device_profile(monkeypatch, sm_version, sm_count, bandwidth, tops)

    w4a4_dense = heuristics_cls.get_config(
        _int_layer_config(sm_version, 4096, 4096, dtypes.int4, dtypes.int4), 1024, gemm_type=GemmType.DENSE
    )
    assert (w4a4_dense["block_shape"], w4a4_dense["num_stages"], w4a4_dense["num_ctas_per_sm"]) == (
        (128, 128, 128),
        3,
        1,
    )

    w2a4_dense = heuristics_cls.get_config(
        _int_layer_config(sm_version, 4096, 4096, dtypes.int4, dtypes.uint2), 1024, gemm_type=GemmType.DENSE
    )
    assert (w2a4_dense["block_shape"], w2a4_dense["num_stages"], w2a4_dense["num_ctas_per_sm"]) == (
        (64, 128, 128),
        3,
        2,
    )

    w3a4_dense = heuristics_cls.get_config(
        _int_layer_config(sm_version, 4096, 4096, dtypes.int4, dtypes.uint3), 1024, gemm_type=GemmType.DENSE
    )
    assert w3a4_dense["block_shape"] == (64, 256, 256)
    w3a4_moe = heuristics_cls.get_config(
        _int_layer_config(sm_version, 1536, 2048, dtypes.int4, dtypes.uint3, num_experts=128),
        8192,
        gemm_type=GemmType.GROUPED_CONTIGUOUS,
    )
    assert (w3a4_moe["block_shape"], w3a4_moe["num_stages"], w3a4_moe["num_ctas_per_sm"]) == (
        (64, 128, 128),
        3,
        2,
    )

    w8a8_dense = heuristics_cls.get_config(
        _int_layer_config(sm_version, 4096, 4096, dtypes.int8, dtypes.int8), 1024, gemm_type=GemmType.DENSE
    )
    assert (w8a8_dense["block_shape"], w8a8_dense["num_stages"], w8a8_dense["num_ctas_per_sm"]) == (
        (128, 128, 64),
        3,
        1,
    )
    w8a8_moe_g64 = heuristics_cls.get_config(
        _int_layer_config(sm_version, 1536, 2048, dtypes.int8, dtypes.int8, group_size=64, num_experts=128),
        8192,
        gemm_type=GemmType.GROUPED_CONTIGUOUS,
    )
    assert (w8a8_moe_g64["block_shape"], w8a8_moe_g64["num_stages"], w8a8_moe_g64["num_ctas_per_sm"]) == (
        (64, 128, 64),
        3,
        2,
    )
    w4a8_g32 = heuristics_cls.get_config(
        _int_layer_config(sm_version, 4096, 4096, dtypes.int8, dtypes.uint4, group_size=32),
        1024,
        gemm_type=GemmType.DENSE,
    )
    assert w4a8_g32["block_shape"] == (128, 128, 64) and w4a8_g32["num_stages"] == 3

    w2a4_g0_m128 = heuristics_cls.get_config(
        _int_layer_config(sm_version, 4096, 14336, dtypes.int4, dtypes.uint2, group_size=0),
        128,
        gemm_type=GemmType.DENSE,
    )
    assert w2a4_g0_m128["block_shape"][0] == 128 and w2a4_g0_m128["num_stages"] == 3

    w4a8_m1 = heuristics_cls.get_config(
        _int_layer_config(sm_version, 4096, 4096, dtypes.int8, dtypes.uint4), 1, gemm_type=GemmType.DENSE
    )
    assert _total_warps(w4a8_m1) == 8 and w4a8_m1["num_stages"] == 3

    moe8_w4a4_g0 = _int_layer_config(
        sm_version, 2048, 4096, dtypes.int4, dtypes.int4, group_size=0, num_experts=8
    )
    moe8_m128 = heuristics_cls.get_config(moe8_w4a4_g0, 256, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert moe8_m128["block_shape"] == (48, 256, 128) and _total_warps(moe8_m128) == 8
    moe8_m1024 = heuristics_cls.get_config(moe8_w4a4_g0, 2048, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert moe8_m1024["block_shape"] == (128, 128, 256) and moe8_m1024["warp_shape"] == (64, 32, 256)


@pytest.mark.usefixtures("_mock_a100_device")
def test_sm80_g0_short_k_and_small_m_policies():
    w4a4_g0 = _int_layer_config(80, 4096, 14336, dtypes.int4, dtypes.int4, group_size=0)
    assert Sm80Heuristics.get_config(w4a4_g0, 1024, gemm_type=GemmType.DENSE)["block_shape"] == (
        128,
        128,
        256,
    )
    assert Sm80Heuristics.get_config(w4a4_g0, 2048, gemm_type=GemmType.DENSE)["block_shape"] == (
        128,
        256,
        128,
    )

    w4a8_g0 = _int_layer_config(80, 4096, 14336, dtypes.int8, dtypes.uint4, group_size=0)
    w4a8_g0_m2048 = Sm80Heuristics.get_config(w4a8_g0, 2048, gemm_type=GemmType.DENSE)
    assert w4a8_g0_m2048["block_shape"] == (128, 128, 128) and not w4a8_g0_m2048["use_stream_k"]

    short_k_a4_g0 = _int_layer_config(80, 2048, 768, dtypes.int4, dtypes.int4, group_size=0, num_experts=128)
    short_k_cfg = Sm80Heuristics.get_config(short_k_a4_g0, 8192, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert short_k_cfg["block_shape"] == (64, 128, 128) and short_k_cfg["num_ctas_per_sm"] == 2

    short_k_w4a4_g128 = _int_layer_config(
        80, 2048, 768, dtypes.int4, dtypes.int4, group_size=128, num_experts=128
    )
    assert (
        Sm80Heuristics.get_config(short_k_w4a4_g128, 8192, gemm_type=GemmType.GROUPED_CONTIGUOUS)[
            "num_stages"
        ]
        == 3
    )

    w4a8_g128 = _int_layer_config(80, 4096, 4096, dtypes.int8, dtypes.uint4, group_size=128)
    assert Sm80Heuristics.get_config(w4a8_g128, 1, gemm_type=GemmType.DENSE)["block_shape"] == (16, 64, 128)

    for b_dt in (dtypes.uint2, dtypes.uint3):
        dense_lowbit = _int_layer_config(80, 4096, 4096, dtypes.int8, b_dt, group_size=128)
        dense_cfg = Sm80Heuristics.get_config(dense_lowbit, 16, gemm_type=GemmType.DENSE)
        assert dense_cfg["block_shape"] == (16, 64, 256) and dense_cfg["warp_shape"] == (16, 32, 128)

        moe_gateup = _int_layer_config(80, 1536, 2048, dtypes.int8, b_dt, group_size=128, num_experts=128)
        moe_cfg = Sm80Heuristics.get_config(moe_gateup, 8, gemm_type=GemmType.GROUPED_CONTIGUOUS)
        assert (moe_cfg["block_shape"], moe_cfg["warp_shape"], moe_cfg["num_ctas_per_sm"]) == (
            (16, 64, 256),
            (16, 32, 128),
            2,
        )

        moe_down = _int_layer_config(80, 2048, 768, dtypes.int8, b_dt, group_size=128, num_experts=128)
        down_cfg = Sm80Heuristics.get_config(moe_down, 8, gemm_type=GemmType.GROUPED_CONTIGUOUS)
        assert down_cfg["block_shape"] == (16, 128, 128) and down_cfg["num_ctas_per_sm"] == 2

    odd_k_w2a8 = _int_layer_config(80, 4096, 384, dtypes.int8, dtypes.uint2, group_size=128)
    odd_k_cfg = Sm80Heuristics.get_config(odd_k_w2a8, 1, gemm_type=GemmType.DENSE)
    assert odd_k_cfg["block_shape"] == (16, 64, 128) and odd_k_cfg["warp_shape"] == (16, 32, 64)

    for b_dt in (dtypes.uint4, dtypes.int8):
        g32_dense = _int_layer_config(80, 4096, 4096, dtypes.int8, b_dt, group_size=32)
        g32_cfg = Sm80Heuristics.get_config(g32_dense, 1024, gemm_type=GemmType.DENSE)
        assert (g32_cfg["block_shape"], g32_cfg["num_stages"], g32_cfg["num_ctas_per_sm"]) == (
            (64, 128, 64),
            5,
            2,
        )


def test_sm8x_batch_invariant_policies(monkeypatch):
    # SM86: A8 g128 retains BK=WK=128 on K=4096 and falls back to 64 on K=1088.
    h86, sm86, cnt86, bw86, tops86 = _SM8X_INT_PROFILES[1]
    _patch_device_profile(monkeypatch, sm86, cnt86, bw86, tops86)

    for b_dt, expected_block, expected_ctas in (
        (dtypes.uint4, (64, 128, 128), 2),
        (dtypes.uint2, (64, 128, 128), 2),
        (dtypes.int8, (128, 128, 128), 1),
    ):
        lc = _int_layer_config(86, 4096, 4096, dtypes.int8, b_dt, group_size=128)
        cfg = h86.get_config(lc, 1024, use_batch_invariant=True, gemm_type=GemmType.DENSE)
        assert cfg["block_shape"] == expected_block
        assert cfg["warp_shape"][2] == cfg["block_shape"][2] == 128
        assert cfg["num_ctas_per_sm"] == expected_ctas
        assert not cfg["use_stream_k"]

    w4a4_bi = h86.get_config(
        _int_layer_config(86, 4096, 4096, dtypes.int4, dtypes.int4, group_size=128),
        1024,
        use_batch_invariant=True,
        gemm_type=GemmType.DENSE,
    )
    assert (w4a4_bi["block_shape"], w4a4_bi["num_stages"], w4a4_bi["num_ctas_per_sm"]) == (
        (64, 128, 128),
        3,
        2,
    )

    k1088 = _int_layer_config(86, 4096, 1088, dtypes.int8, dtypes.uint4, group_size=64)
    k1088_cfg = h86.get_config(k1088, 1024, use_batch_invariant=True, gemm_type=GemmType.DENSE)
    assert k1088_cfg["block_shape"][2] == k1088_cfg["warp_shape"][2] == 64
    assert not k1088_cfg["use_stream_k"]

    # SM80: A8 g128 also retains BK=WK=128.
    h80, sm80, cnt80, bw80, tops80 = _SM8X_INT_PROFILES[0]
    _patch_device_profile(monkeypatch, sm80, cnt80, bw80, tops80)
    sm80_bi = h80.get_config(
        _int_layer_config(80, 4096, 4096, dtypes.int8, dtypes.uint4, group_size=128),
        1024,
        use_batch_invariant=True,
        gemm_type=GemmType.DENSE,
    )
    assert sm80_bi["block_shape"][2] == sm80_bi["warp_shape"][2] == 128
    assert not sm80_bi["use_stream_k"]

    sm80_bi_g32 = h80.get_config(
        _int_layer_config(80, 4096, 4096, dtypes.int8, dtypes.uint4, group_size=32),
        1024,
        use_batch_invariant=True,
        gemm_type=GemmType.DENSE,
    )
    assert sm80_bi_g32["block_shape"] == (64, 128, 64) and not sm80_bi_g32["use_stream_k"]


def test_sm8x_zero_point_and_dual_group_policies(monkeypatch):
    # SM86: in_gs=128 selects 64x128x128 s=2 c=2 (8 warps/SM, zero spill) rather than s=3 c=1.
    h86, sm86, cnt86, bw86, tops86 = _SM8X_INT_PROFILES[1]
    _patch_device_profile(monkeypatch, sm86, cnt86, bw86, tops86)

    for a_dt, b_dt in ((dtypes.int4, dtypes.int4), (dtypes.int4, dtypes.uint2), (dtypes.int8, dtypes.uint4)):
        lc = _int_layer_config(
            86, 1536, 2048, a_dt, b_dt, group_size=128, input_scale_group_size=128, num_experts=128
        )
        cfg = h86.get_config(lc, 8192, gemm_type=GemmType.GROUPED_CONTIGUOUS)
        assert (cfg["block_shape"], cfg["num_stages"], cfg["num_ctas_per_sm"]) == ((64, 128, 128), 2, 2)
        assert _total_warps(cfg) == 8

    # SM86 zp=True with 512 experts stays legal within 99 KB.
    zp_e512 = _int_layer_config(
        86, 1536, 2048, dtypes.int4, dtypes.int4, group_size=128, has_zero_point=True, num_experts=512
    )
    zp_cfg = h86.get_config(zp_e512, 32768, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    smem = estimate_smem_size_layer(
        zp_e512,
        zp_cfg["block_shape"],
        GemmType.GROUPED_CONTIGUOUS,
        zp_cfg["num_stages"],
        warp_shape=zp_cfg["warp_shape"],
    )
    assert smem * zp_cfg["num_ctas_per_sm"] <= h86.max_smem_size

    # SM80: A8 in_gs=128 caps W4A8 to s<=3 and W8A8 to s=2 while preserving A4 high stages.
    h80, sm80, cnt80, bw80, tops80 = _SM8X_INT_PROFILES[0]
    _patch_device_profile(monkeypatch, sm80, cnt80, bw80, tops80)
    assert (
        h80.get_config(
            _int_layer_config(80, 4096, 4096, dtypes.int8, dtypes.uint4, input_scale_group_size=128), 1024
        )["num_stages"]
        == 3
    )
    assert (
        h80.get_config(
            _int_layer_config(80, 4096, 4096, dtypes.int8, dtypes.int8, input_scale_group_size=128), 1024
        )["num_stages"]
        == 2
    )
    assert (
        h80.get_config(
            _int_layer_config(80, 4096, 4096, dtypes.int4, dtypes.int4, input_scale_group_size=128), 1024
        )["num_stages"]
        == 5
    )


def test_sm8x_skewed_moe_block_m_selection(monkeypatch):
    for hcls, sm, cnt, bw, tops in _SM8X_INT_PROFILES[:2]:
        _patch_device_profile(monkeypatch, sm, cnt, bw, tops)
        for a_dt, b_dt in ((dtypes.int4, dtypes.int4), (dtypes.int8, dtypes.uint4)):
            lc = _int_layer_config(sm, 1536, 2048, a_dt, b_dt, group_size=128, num_experts=128)
            prob_1024 = TuningProblem(
                layer_config=lc,
                shape_m=8192,
                gemm_type=GemmType.INDEXED,
                device=hcls.get_device_profile(include_grid_size=True),
                expert_probability_cv=0.0,
            )
            assert select_sm8x_int_block_m(prob_1024, 64) == 64

    # W4A8 at M=512 (4096 rows) adapts BM from 48 (cv=0.0) to 32 (cv=1.0) on SM86.
    h86, sm86, cnt86, bw86, tops86 = _SM8X_INT_PROFILES[1]
    _patch_device_profile(monkeypatch, sm86, cnt86, bw86, tops86)
    lc_w4a8 = _int_layer_config(86, 1536, 2048, dtypes.int8, dtypes.uint4, group_size=128, num_experts=128)
    for cv, expected_bm in ((0.0, 48), (1.0, 32)):
        prob = TuningProblem(
            layer_config=lc_w4a8,
            shape_m=4096,
            gemm_type=GemmType.INDEXED,
            device=h86.get_device_profile(include_grid_size=True),
            expert_probability_cv=cv,
        )
        assert select_sm8x_int_block_m(prob, 64) == expected_bm


def test_sm8x_int_policy_does_not_affect_fp8_a16_or_sm90_sm120(monkeypatch):
    from humming.tune.sm90 import Sm90Heuristics
    from humming.tune.sm120 import Sm120Heuristics

    h89, sm89, cnt89, bw89, tops89 = _SM8X_INT_PROFILES[3]
    _patch_device_profile(monkeypatch, sm89, cnt89, bw89, tops89)
    fp8_layer = _int_layer_config(89, 4096, 4096, dtypes.float8e4m3, dtypes.float8e4m3, group_size=128)
    assert not h89._uses_sm8x_int_policy(fp8_layer)
    fp8_cfg = h89.get_config(fp8_layer, 1024, gemm_type=GemmType.DENSE)
    assert (fp8_cfg["block_shape"], fp8_cfg["num_stages"], fp8_cfg["num_ctas_per_sm"]) == (
        (64, 256, 128),
        2,
        1,
    )

    assert not Sm80Heuristics._uses_sm8x_int_policy(_w4a16_layer_config(4096, 4096, sm_version=80))
    assert not Sm90Heuristics._uses_sm8x_int_policy(
        _int_layer_config(90, 4096, 4096, dtypes.int4, dtypes.int4)
    )
    assert not Sm120Heuristics._uses_sm8x_int_policy(
        _int_layer_config(120, 4096, 4096, dtypes.int4, dtypes.int4)
    )

    sm120_tops = {
        "float16": 209.5,
        "bfloat16": 209.5,
        "int8": 838.0,
        "int4": 1676.0,
        "float8e4m3": 838.0,
        "float8e5m2": 838.0,
        "float4e2m1": 1676.0,
    }
    _patch_device_profile(monkeypatch, 120, 170, 1792.0, sm120_tops)
    sm120_moe = Sm120Heuristics.get_config(
        _int_layer_config(120, 1536, 2048, dtypes.int4, dtypes.int4, num_experts=128),
        8192,
        gemm_type=GemmType.GROUPED_CONTIGUOUS,
    )
    assert sm120_moe["block_shape"] == (48, 256, 256) and sm120_moe["num_ctas_per_sm"] == 1
    sm120_g0 = Sm120Heuristics.get_config(
        _int_layer_config(120, 4096, 4096, dtypes.int4, dtypes.uint2, group_size=0),
        1024,
        gemm_type=GemmType.DENSE,
    )
    assert sm120_g0["block_shape"] == (128, 256, 256) and sm120_g0["warp_shape"] == (128, 32, 256)
