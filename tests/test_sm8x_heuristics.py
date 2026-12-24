import dataclasses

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


def _assert_legal_on_a100(layer_config, shape_m, config, gemm_type=GemmType.DENSE):
    device = DeviceProfile(
        name="A100", sm_version=80, num_sms=108, max_smem_size=Sm80Heuristics.max_smem_size
    )
    problem = TuningProblem(layer_config=layer_config, shape_m=shape_m, gemm_type=gemm_type, device=device)
    schedule_fields = ("block_shape", "warp_shape", "use_stream_k", "num_stages", "num_ctas_per_sm")
    values = {name: config[name] for name in schedule_fields}
    values["consumer_stage_unroll"] = config.get("consumer_stage_unroll")
    candidate = ScheduleCandidate.from_config("heuristic", values)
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


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize("a_dtype,group", [(dtypes.int4, 64), (dtypes.int8, 32), (dtypes.int8, 128)])
@pytest.mark.parametrize(
    "m_tiles,k_tiles,num_experts,expected_n",
    [
        (18, 48, 0, 128),  # two full waves
        (18, 50, 0, 64),  # two unrolled tail iterations
        (6, 36, 0, 64),  # too few blocks for the wider tile
        (3, 48, 0, None),  # neither width covers enough SMs
        (7, 30, 0, None),  # too few resident warps with the wider tile
        (14, 48, 2, 128),  # expert padding fits the same wave
        (14, 48, 6, None),  # expert padding can start another wave
        (16, 72, 0, None),  # long slices amortize the reduction
        (30, 48, 0, None),  # at least three complete waves
    ],
)
def test_sm8x_grouped_output_grid(monkeypatch, a_dtype, group, m_tiles, k_tiles, num_experts, expected_n):
    monkeypatch.setattr(DeviceInfo, "sm_clock_khz", property(lambda self: 1410000))
    mma_k = 256 // a_dtype.num_bits
    shape_m = m_tiles * 64
    layer = LayerConfig(
        sm_version=80,
        shape_n=24 * 128,
        shape_k=k_tiles * 2 * mma_k,
        num_experts=num_experts,
        a_dtype=a_dtype,
        b_dtype=dtypes.uint3,
        c_dtype=dtypes.bfloat16,
        weight_scale_group_size=group,
    )
    gemm_type = GemmType.GROUPED_CONTIGUOUS if num_experts else GemmType.DENSE
    config = Sm80Heuristics.get_config(layer, shape_m, gemm_type=gemm_type)
    _assert_legal_on_a100(layer, shape_m, config, gemm_type)
    if expected_n is None:
        assert config["use_stream_k"]
        return

    assert not config["use_stream_k"]
    assert config["block_shape"][1] == expected_n
    assert config["warp_shape"][1] * 4 == expected_n
    assert config["num_stages"] == 3
    assert config["num_ctas_per_sm"] == (2 if expected_n == 128 else 3)
    expected_k = max(group, 2 * mma_k)
    assert config["block_shape"][2] == config["warp_shape"][2] == expected_k
    assert config.get("consumer_stage_unroll") == (2 if group > 2 * mma_k else None)


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize(
    "m_tiles,k_tiles,group,use_int_scale,expected_k,stream_k",
    [
        (18, 48, 64, True, 128, False),  # two integer groups per tile
        (18, 48, 64, False, 64, False),  # floating scales
        (18, 48, 32, True, 64, False),  # multiple groups already share a tile
        (18, 30, 64, True, 64, False),  # too little work for two-stage pairing
        (18, 42, 64, True, 128, False),  # one vector per lane on a full grid
        (18, 49, 64, True, 64, False),  # unaligned K
        (18, 50, 64, True, 64, False),  # narrower N tile
        (30, 48, 128, False, 128, True),  # Stream-K with enough output tiles
        (30, 48, 64, True, 64, True),  # Stream-K already covers the group
    ],
)
def test_sm8x_grouped_k_tile(monkeypatch, m_tiles, k_tiles, group, use_int_scale, expected_k, stream_k):
    monkeypatch.setattr(DeviceInfo, "sm_clock_khz", property(lambda self: 1410000))
    layer = LayerConfig(
        sm_version=80,
        shape_n=24 * 128,
        shape_k=k_tiles * 64,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.uint2,
        c_dtype=dtypes.bfloat16,
        weight_scale_group_size=group,
        use_int_weight_scale=use_int_scale,
    )
    shape_m = m_tiles * 64
    config = Sm80Heuristics.get_config(layer, shape_m)
    _assert_legal_on_a100(layer, shape_m, config)
    assert config["block_shape"][2] == config["warp_shape"][2] == expected_k
    assert config["use_stream_k"] == stream_k
    if expected_k == 128:
        assert config["num_stages"] == 2
    assert config.get("consumer_stage_unroll") == (1 if expected_k == 128 and not stream_k else None)


@pytest.mark.usefixtures("_mock_a100_device")
@pytest.mark.parametrize(
    "n_tiles,k_tiles,group,experts,expected_n,expected_k,stream_k",
    [
        (13, 10, 128, 4, 128, 64, True),  # not enough work to widen K
        (13, 16, 128, 4, 64, 128, False),  # two narrower tiles fit a single wave
        (13, 16, 256, 4, 64, 256, False),  # one full group fits shared memory
        (17, 20, 128, 0, 128, 128, True),  # sparse grid with long K slices
        (18, 36, 256, 0, 64, 128, True),  # narrower tiles reduce group padding
        (90, 36, 256, 0, 128, 256, True),  # long Stream-K slices
    ],
)
def test_sm8x_sparse_grouped_grid(
    monkeypatch, n_tiles, k_tiles, group, experts, expected_n, expected_k, stream_k
):
    monkeypatch.setattr(DeviceInfo, "sm_clock_khz", property(lambda self: 1410000))
    layer = LayerConfig(
        sm_version=80,
        shape_n=n_tiles * 128,
        num_experts=experts,
        shape_k=k_tiles * 128,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.uint4,
        c_dtype=dtypes.bfloat16,
        weight_scale_group_size=group,
    )
    shape_m = 7 * 64
    gemm_type = GemmType.GROUPED_CONTIGUOUS if experts else GemmType.DENSE
    config = Sm80Heuristics.get_config(layer, shape_m, gemm_type=gemm_type)
    _assert_legal_on_a100(layer, shape_m, config, gemm_type)
    assert config["block_shape"] == (64, expected_n, expected_k)
    assert config["use_stream_k"] == stream_k


@pytest.mark.parametrize("heuristics", [Sm86Heuristics, Sm89Heuristics])
@pytest.mark.parametrize("a_dtype,b_dtype", [(dtypes.int4, dtypes.uint2), (dtypes.int8, dtypes.int8)])
def test_sm8x_split_wide_grouped_tile(heuristics, a_dtype, b_dtype):
    layer = LayerConfig(
        sm_version=heuristics.sm_version,
        shape_n=8 * 256,
        shape_k=1280,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        c_dtype=dtypes.bfloat16,
        weight_scale_group_size=64,
    )
    config = heuristics.get_config(layer, 8 * 64)
    block = config["block_shape"]
    warp = config["warp_shape"]
    assert not config["use_stream_k"]
    assert block[1] == 4 * warp[1] == 128
    assert config["num_ctas_per_sm"] == 2
    size = estimate_smem_size_layer(layer, block, GemmType.DENSE, config["num_stages"], warp_shape=warp)
    assert 2 * size <= heuristics.max_smem_size
