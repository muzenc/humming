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
    monkeypatch.setattr(DeviceInfo, "is_ppu", property(lambda self: False))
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


@pytest.mark.parametrize("sm_version", [75, 80, 86, 87, 89, 90, 100, 120])
@pytest.mark.parametrize("b_dtype", [dtypes.int2, dtypes.uint2], ids=str)
@pytest.mark.parametrize("has_zero_point", [False, True])
@pytest.mark.parametrize("weight_scale_group_size", [0, 32, 64, 128])
@pytest.mark.parametrize("disable_patch", [False, True])
@pytest.mark.parametrize("is_ppu", [False, True])
def test_w2a8_flat_ldmatrix_config_matrix(
    monkeypatch,
    sm_version,
    b_dtype,
    has_zero_point,
    weight_scale_group_size,
    disable_patch,
    is_ppu,
):
    monkeypatch.setattr(DeviceInfo, "is_ppu", property(lambda self: is_ppu))
    monkeypatch.setattr("humming.config.config._cuda_compiler_version", lambda _: (12, 8))
    monkeypatch.setenv("HUMMING_DISABLE_PATCH_CUBIN", "1" if disable_patch else "0")

    config = LayerConfig(
        sm_version=sm_version,
        shape_n=1024,
        shape_k=1024,
        a_dtype=dtypes.int8,
        b_dtype=b_dtype,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=weight_scale_group_size,
        has_zero_point=has_zero_point,
    )

    expected_flat = (80 <= sm_version < 90) and not is_ppu and not has_zero_point and not disable_patch
    assert config.use_ldmatrix_dequant is expected_flat
    assert config.use_flat_weight is expected_flat
    assert config.use_raw_weight is False
    assert config.use_native_dequant is False
    assert config.should_apply_bs_on_c == (is_ppu or weight_scale_group_size == 0)
    assert config.weight_shape_n == 1024
    assert config.weight_shape_k == 1024

    if sm_version == 90 and weight_scale_group_size == 128:
        assert config.use_packed_k_layout is True
    else:
        assert config.use_packed_k_layout is False

    if expected_flat and weight_scale_group_size in (0, 64, 128):
        w2a4_config = LayerConfig(
            sm_version=sm_version,
            shape_n=1024,
            shape_k=1024,
            a_dtype=dtypes.int4,
            b_dtype=b_dtype,
            c_dtype=dtypes.bfloat16,
            bs_dtype=dtypes.bfloat16,
            weight_scale_group_size=weight_scale_group_size,
            has_zero_point=False,
        )
        assert w2a4_config.use_ldmatrix_dequant is True
        assert w2a4_config.use_flat_weight is True
        assert w2a4_config.weight_shape_n == config.weight_shape_n
        assert w2a4_config.weight_shape_k == config.weight_shape_k
        assert w2a4_config.should_apply_bs_on_c == config.should_apply_bs_on_c
        assert w2a4_config.use_int_weight_scale == config.use_int_weight_scale


@pytest.mark.parametrize(
    "heuristics_cls,sm_version,sm_count,mem_bw,int8_tops",
    [
        (Sm80Heuristics, 80, 108, 2039.0, 624.0),
        (Sm86Heuristics, 86, 68, 760.0, 244.4),
        (Sm89Heuristics, 89, 58, 300.0, 485.0),
    ],
)
@pytest.mark.parametrize(
    "gemm_type",
    [GemmType.DENSE, GemmType.INDEXED, GemmType.GROUPED_CONTIGUOUS, GemmType.GROUPED_MASKED],
)
@pytest.mark.parametrize(
    "weight_scale_group_size,input_scale_group_size",
    [(0, 0), (32, 0), (64, 0), (128, 0), (0, 128), (128, 128)],
)
@pytest.mark.parametrize("shape_m", [1, 16, 64, 128, 1024])
@pytest.mark.parametrize("use_batch_invariant", [False, True])
def test_w2a8_sm8x_heuristics_legal_and_within_smem(
    monkeypatch,
    heuristics_cls,
    sm_version,
    sm_count,
    mem_bw,
    int8_tops,
    gemm_type,
    weight_scale_group_size,
    input_scale_group_size,
    shape_m,
    use_batch_invariant,
):
    tensorcore_tops = {
        "float16": int8_tops / 2,
        "bfloat16": int8_tops / 2,
        "int8": int8_tops,
        "int4": int8_tops * 2,
    }
    monkeypatch.setattr(DeviceInfo, "sm_count", property(lambda self: sm_count))
    monkeypatch.setattr(DeviceInfo, "sm_version", property(lambda self: sm_version))
    monkeypatch.setattr(DeviceInfo, "is_ppu", property(lambda self: False))
    monkeypatch.setattr(DeviceInfo, "memory_bandwidth_gbps", property(lambda self: mem_bw))
    monkeypatch.setattr(DeviceInfo, "tensorcore_tops", property(lambda self: tensorcore_tops))
    monkeypatch.setenv("HUMMING_DISABLE_PATCH_CUBIN", "0")

    layer_config = LayerConfig(
        sm_version=sm_version,
        shape_n=4096,
        shape_k=4096,
        num_experts=0 if gemm_type == GemmType.DENSE else 8,
        a_dtype=dtypes.int8,
        b_dtype=dtypes.int2,
        c_dtype=dtypes.bfloat16,
        bs_dtype=dtypes.bfloat16,
        weight_scale_group_size=weight_scale_group_size,
        input_scale_group_size=input_scale_group_size,
    )
    assert layer_config.use_ldmatrix_dequant is True
    assert layer_config.use_flat_weight is True

    config = heuristics_cls.get_config(
        layer_config,
        shape_m=shape_m,
        use_batch_invariant=use_batch_invariant,
        gemm_type=gemm_type,
    )
    warp_shape = config["warp_shape"]
    assert warp_shape[2] >= 64 and (warp_shape[2] // 32) % 2 == 0

    smem_size = estimate_smem_size_layer(
        layer_config,
        config["block_shape"],
        gemm_type,
        config["num_stages"],
        warp_shape=warp_shape,
        output_chunk_rows=config.get("output_chunk_rows", 0),
    )
    assert smem_size * config["num_ctas_per_sm"] <= heuristics_cls.max_smem_size

    device = DeviceProfile(
        name=f"SM{sm_version}",
        sm_version=sm_version,
        num_sms=sm_count,
        max_smem_size=heuristics_cls.max_smem_size,
    )
    problem = TuningProblem(
        layer_config=layer_config,
        shape_m=shape_m,
        gemm_type=gemm_type,
        device=device,
        use_batch_invariant=use_batch_invariant,
    )
    schedule_fields = ("block_shape", "warp_shape", "use_stream_k", "num_stages", "num_ctas_per_sm")
    candidate = ScheduleCandidate.from_config("w2a8", {name: config[name] for name in schedule_fields})
    analysis = analyze_candidate(problem, candidate)
    assert analysis.legal, analysis.rejection_reasons
