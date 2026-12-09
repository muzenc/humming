import dataclasses
import math

import pytest

from humming import dtypes
from humming.config import GemmType, LayerConfig
from humming.device import DeviceInfo
from humming.tune.base import DeviceHeuristics
from humming.tune.candidate import DeviceProfile, ScheduleCandidate, TuningProblem, analyze_candidate
from humming.tune.sm8x import Sm80Heuristics, Sm86Heuristics, Sm87Heuristics, Sm89Heuristics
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

_SM8X_INT_WORKLOADS = [
    (4096, 4096, 0, GemmType.DENSE, 1),
    (4096, 4096, 0, GemmType.DENSE, 128),
    (4096, 4096, 0, GemmType.DENSE, 1024),
    (1536, 2048, 128, GemmType.GROUPED_CONTIGUOUS, 8),
    (1536, 2048, 128, GemmType.GROUPED_CONTIGUOUS, 8192),
    (2048, 768, 128, GemmType.GROUPED_CONTIGUOUS, 8192),
    (1536, 2048, 512, GemmType.GROUPED_CONTIGUOUS, 32768),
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
    group_size=128,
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
    )


def _total_warps(config):
    warps_per_cta = math.prod(
        b // w for b, w in zip(config["block_shape"], config["warp_shape"], strict=True)
    )
    return warps_per_cta * config["num_ctas_per_sm"]


@pytest.mark.parametrize("heuristics_cls,sm_version,sm_count,bandwidth,tops", _SM8X_INT_PROFILES)
@pytest.mark.parametrize("a_dtype,b_dtype", _SM8X_INT_DTYPE_PAIRS)
@pytest.mark.parametrize("weight_scale_group_size", [0, 64, 128])
@pytest.mark.parametrize("shape_n,shape_k,num_experts,gemm_type,shape_m", _SM8X_INT_WORKLOADS)
def test_sm8x_int_mma_configs_are_legal_and_fit_in_smem(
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

    device = DeviceProfile(
        name=f"SM{sm_version}",
        sm_version=sm_version,
        num_sms=sm_count,
        max_smem_size=heuristics_cls.max_smem_size,
    )
    problem = TuningProblem(layer_config=layer_config, shape_m=shape_m, gemm_type=gemm_type, device=device)
    schedule_fields = ("block_shape", "warp_shape", "use_stream_k", "num_stages", "num_ctas_per_sm")
    candidate = ScheduleCandidate.from_config("int_mma", {name: config[name] for name in schedule_fields})
    analysis = analyze_candidate(problem, candidate)
    assert analysis.legal, analysis.rejection_reasons

    if sm_version == 80:
        assert config["warp_shape"][0] <= 64
    is_sm86_89_dense_w8a8 = sm_version in (86, 89) and b_dtype == dtypes.int8 and gemm_type == GemmType.DENSE
    is_sm86_89_small_m = sm_version in (86, 89) and config["block_shape"][0] <= 16
    if (
        a_dtype == dtypes.int8
        and weight_scale_group_size == 128
        and not is_sm86_89_dense_w8a8
        and not is_sm86_89_small_m
    ):
        assert 128 <= config["block_shape"][2] <= 256
    if num_experts == 128 and shape_m == 8192:
        assert config["block_shape"][0] == 64


@pytest.mark.parametrize("heuristics_cls,sm_version,sm_count,bandwidth,tops", _SM8X_INT_PROFILES[1:])
@pytest.mark.parametrize(
    "b_dtype,expected_dense_block,expected_dense_warp,expected_dense_stages,expected_dense_ctas",
    [
        (dtypes.uint2, (64, 128, 128), (64, 32, 128), 3, 2),
        (dtypes.uint3, (64, 256, 256), (64, 32, 256), 2, 1),
        (dtypes.int4, (128, 128, 128), (64, 32, 128), 3, 1),
    ],
)
@pytest.mark.parametrize("weight_scale_group_size", [64, 128])
def test_sm86_sm89_a4_group_scale_tiles(
    monkeypatch,
    heuristics_cls,
    sm_version,
    sm_count,
    bandwidth,
    tops,
    b_dtype,
    expected_dense_block,
    expected_dense_warp,
    expected_dense_stages,
    expected_dense_ctas,
    weight_scale_group_size,
):
    _patch_device_profile(monkeypatch, sm_version, sm_count, bandwidth, tops)

    dense_layer = _int_layer_config(
        sm_version, 4096, 4096, dtypes.int4, b_dtype, group_size=weight_scale_group_size
    )
    dense_config = heuristics_cls.get_config(dense_layer, shape_m=1024, gemm_type=GemmType.DENSE)
    assert dense_config["block_shape"] == expected_dense_block
    assert dense_config["warp_shape"] == expected_dense_warp
    assert dense_config["num_stages"] == expected_dense_stages
    assert dense_config["num_ctas_per_sm"] == expected_dense_ctas

    moe_layer = _int_layer_config(
        sm_version, 1536, 2048, dtypes.int4, b_dtype, group_size=weight_scale_group_size, num_experts=128
    )
    moe_config = heuristics_cls.get_config(moe_layer, shape_m=8192, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert moe_config["block_shape"] == (64, 128, 128)
    assert moe_config["warp_shape"] == (64, 32, 128)
    assert moe_config["num_stages"] == 3
    assert moe_config["num_ctas_per_sm"] == 2


@pytest.mark.parametrize("heuristics_cls,sm_version,sm_count,bandwidth,tops", _SM8X_INT_PROFILES[1:])
def test_sm86_sm89_w8a8_group_scale_tiles(monkeypatch, heuristics_cls, sm_version, sm_count, bandwidth, tops):
    _patch_device_profile(monkeypatch, sm_version, sm_count, bandwidth, tops)

    for group_size in (64, 128):
        dense_layer = _int_layer_config(
            sm_version, 4096, 4096, dtypes.int8, dtypes.int8, group_size=group_size
        )
        dense_config = heuristics_cls.get_config(dense_layer, shape_m=1024, gemm_type=GemmType.DENSE)
        assert dense_config["block_shape"] == (128, 128, 64)
        assert dense_config["warp_shape"] == (64, 32, 64)
        assert dense_config["num_stages"] == 3
        assert dense_config["num_ctas_per_sm"] == 1

    moe_g64_layer = _int_layer_config(
        sm_version, 1536, 2048, dtypes.int8, dtypes.int8, group_size=64, num_experts=128
    )
    moe_g64_config = heuristics_cls.get_config(
        moe_g64_layer, shape_m=8192, gemm_type=GemmType.GROUPED_CONTIGUOUS
    )
    assert moe_g64_config["block_shape"] == (64, 128, 64)
    assert moe_g64_config["warp_shape"] == (64, 32, 64)
    assert moe_g64_config["num_stages"] == 3
    assert moe_g64_config["num_ctas_per_sm"] == 2

    moe_g128_layer = dataclasses.replace(moe_g64_layer, weight_scale_group_size=128)
    moe_g128_config = heuristics_cls.get_config(
        moe_g128_layer, shape_m=8192, gemm_type=GemmType.GROUPED_CONTIGUOUS
    )
    assert moe_g128_config["block_shape"] == (64, 256, 128)
    assert moe_g128_config["warp_shape"] == (64, 32, 128)
    assert moe_g128_config["num_stages"] == 2
    assert moe_g128_config["num_ctas_per_sm"] == 1


@pytest.mark.parametrize("heuristics_cls,sm_version,sm_count,bandwidth,tops", _SM8X_INT_PROFILES[1:])
@pytest.mark.parametrize("b_dtype", [dtypes.uint2, dtypes.uint3])
def test_sm86_sm89_dense_a4_g0_m128_preserves_block_m_128(
    monkeypatch, heuristics_cls, sm_version, sm_count, bandwidth, tops, b_dtype
):
    _patch_device_profile(monkeypatch, sm_version, sm_count, bandwidth, tops)
    layer_config = _int_layer_config(sm_version, 4096, 14336, dtypes.int4, b_dtype, group_size=0)

    config = heuristics_cls.get_config(layer_config, shape_m=128, gemm_type=GemmType.DENSE)

    assert config["block_shape"] == (128, 64, 256)
    assert config["warp_shape"] == (128, 16, 128)
    assert config["num_stages"] == 3
    assert config["num_ctas_per_sm"] == 1


@pytest.mark.parametrize("heuristics_cls,sm_version,sm_count,bandwidth,tops", _SM8X_INT_PROFILES[1:])
@pytest.mark.parametrize("b_dtype", [dtypes.uint4, dtypes.int8])
def test_sm86_sm89_a8_g128_small_m_keeps_eight_warps_and_three_stages(
    monkeypatch, heuristics_cls, sm_version, sm_count, bandwidth, tops, b_dtype
):
    _patch_device_profile(monkeypatch, sm_version, sm_count, bandwidth, tops)

    dense_layer = _int_layer_config(sm_version, 4096, 4096, dtypes.int8, b_dtype, group_size=128)
    dense_config = heuristics_cls.get_config(dense_layer, shape_m=1, gemm_type=GemmType.DENSE)
    assert dense_config["block_shape"] == (16, 64, 256)
    assert dense_config["warp_shape"] == (16, 32, 64)
    assert _total_warps(dense_config) == 8
    assert dense_config["num_stages"] == 3

    moe_layer = _int_layer_config(
        sm_version, 2048, 768, dtypes.int8, b_dtype, group_size=128, num_experts=128
    )
    moe_config = heuristics_cls.get_config(moe_layer, shape_m=8, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert moe_config["block_shape"] == (16, 256, 64)
    assert moe_config["warp_shape"] == (16, 32, 64)
    assert _total_warps(moe_config) == 8
    assert moe_config["num_stages"] == 3


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize("b_dtype", [dtypes.uint4, dtypes.int8])
def test_sm80_a8_g128_small_m_preserves_min_group_k(b_dtype):
    dense_layer = _int_layer_config(80, 4096, 4096, dtypes.int8, b_dtype, group_size=128)
    dense_config = Sm80Heuristics.get_config(dense_layer, shape_m=1, gemm_type=GemmType.DENSE)
    assert dense_config["block_shape"] == (16, 64, 128)
    assert dense_config["warp_shape"] == (16, 32, 64)

    moe_layer = _int_layer_config(80, 2048, 768, dtypes.int8, b_dtype, group_size=128, num_experts=128)
    moe_config = Sm80Heuristics.get_config(moe_layer, shape_m=8, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    assert moe_config["block_shape"][2] >= 128


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize(
    "a_dtype,b_dtype,group_size,shape_m,expected_stages",
    [
        (dtypes.int4, dtypes.int4, 128, 8192, 3),
        (dtypes.int4, dtypes.int4, 128, 16384, 3),
        (dtypes.int4, dtypes.uint2, 128, 8192, 5),
        (dtypes.int4, dtypes.uint2, 128, 16384, 5),
        (dtypes.int8, dtypes.uint4, 128, 8192, 3),
        (dtypes.int8, dtypes.uint4, 128, 16384, 3),
        (dtypes.int4, dtypes.uint2, 0, 8192, None),
        (dtypes.int4, dtypes.uint3, 0, 8192, None),
        (dtypes.int4, dtypes.int4, 0, 8192, None),
    ],
)
def test_sm80_short_k_moe_int_tiles(a_dtype, b_dtype, group_size, shape_m, expected_stages):
    layer_config = _int_layer_config(80, 2048, 768, a_dtype, b_dtype, group_size=group_size, num_experts=128)

    config = Sm80Heuristics.get_config(layer_config, shape_m=shape_m, gemm_type=GemmType.GROUPED_CONTIGUOUS)

    assert config["block_shape"] == (64, 128, 128)
    assert config["warp_shape"] == (64, 32, 128)
    assert config["num_ctas_per_sm"] == 2
    assert not config["use_stream_k"]
    if expected_stages is not None:
        assert config["num_stages"] == expected_stages


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize(
    "a_dtype,b_dtype,expected_m2048_block",
    [
        (dtypes.int4, dtypes.int4, (128, 256, 128)),
        (dtypes.int8, dtypes.int8, (128, 256, 64)),
        (dtypes.int4, dtypes.uint3, (128, 128, 256)),
        (dtypes.int8, dtypes.uint4, (128, 128, 128)),
    ],
)
def test_sm80_dense_int_g0_tiles(a_dtype, b_dtype, expected_m2048_block):
    layer_config = _int_layer_config(80, 4096, 14336, a_dtype, b_dtype, group_size=0)

    m128_config = Sm80Heuristics.get_config(layer_config, shape_m=128, gemm_type=GemmType.DENSE)
    m1024_config = Sm80Heuristics.get_config(layer_config, shape_m=1024, gemm_type=GemmType.DENSE)
    m2048_config = Sm80Heuristics.get_config(layer_config, shape_m=2048, gemm_type=GemmType.DENSE)

    assert m128_config["block_shape"][:2] == (128, 64)
    assert m128_config["warp_shape"][0] == 64
    assert m1024_config["block_shape"] == (128, 128, 1024 // a_dtype.num_bits)
    assert m1024_config["warp_shape"] == (64, 32, 1024 // a_dtype.num_bits)
    assert m2048_config["block_shape"] == expected_m2048_block
    if a_dtype.num_bits != b_dtype.num_bits:
        assert not m2048_config["use_stream_k"]


def test_sm89_fp8_and_sm120_unaffected_by_sm8x_int_rules(monkeypatch):
    from humming.tune.sm120 import Sm120Heuristics

    heuristics_cls, sm_version, sm_count, bandwidth, tops = _SM8X_INT_PROFILES[2]
    _patch_device_profile(monkeypatch, sm_version, sm_count, bandwidth, tops)
    fp8_layer = _int_layer_config(89, 4096, 4096, dtypes.float8e4m3, dtypes.float8e4m3, group_size=128)
    fp8_config = heuristics_cls.get_config(fp8_layer, shape_m=1024, gemm_type=GemmType.DENSE)
    assert fp8_config["block_shape"] == (64, 256, 128)
    assert fp8_config["warp_shape"] == (64, 32, 128)
    assert fp8_config["num_stages"] == 2
    assert fp8_config["num_ctas_per_sm"] == 1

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

    sm120_moe_layer = _int_layer_config(
        120, 1536, 2048, dtypes.int4, dtypes.int4, group_size=128, num_experts=128
    )
    sm120_moe_config = Sm120Heuristics.get_config(
        sm120_moe_layer, shape_m=8192, gemm_type=GemmType.GROUPED_CONTIGUOUS
    )
    assert sm120_moe_config["block_shape"] == (48, 256, 256)
    assert sm120_moe_config["num_ctas_per_sm"] == 1

    sm120_g0_layer = _int_layer_config(120, 4096, 4096, dtypes.int4, dtypes.uint2, group_size=0)
    sm120_g0_config = Sm120Heuristics.get_config(sm120_g0_layer, shape_m=1024, gemm_type=GemmType.DENSE)
    assert sm120_g0_config["block_shape"] == (128, 256, 256)
    assert sm120_g0_config["warp_shape"] == (128, 32, 256)
