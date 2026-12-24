import math

from humming import dtypes
from humming.config import GemmType, LayerConfig
from humming.config.mma import prefer_fast_group_promotion
from humming.device import current_device
from humming.tune.base import DeviceHeuristics
from humming.utils.math import ceil_div, round_up
from humming.utils.smem import estimate_smem_size_layer


def _has_short_stream_k_tail(
    layer: LayerConfig, tiles: int, extra_tiles: int, block_k: int, wave: int, stages: int
) -> bool:
    # Only the last wave normally splits K. Mirror Scheduler's small-tail
    # merge and round each slice up to whole scale groups.
    full_waves, tail = divmod(tiles, wave)
    if full_waves >= 3 or tail + extra_tiles > wave:
        return False
    if full_waves and tail and tail * 10 <= wave:
        tail += wave
    k_iters = ceil_div(layer.shape_k - layer.pad_shape_k, block_k)
    alignment = max(1, layer.weight_scale_group_size // block_k)
    slice_iters = round_up(ceil_div(tail * k_iters, wave), alignment)
    return slice_iters < 6 * stages


class Sm80Heuristics(DeviceHeuristics):
    max_smem_size: int = 163 * 1024
    sm_version: int = 80
    b16_allowed_dtypes: list[dtypes.DataType] = [dtypes.float16, dtypes.bfloat16]
    b8_allowed_dtypes: list[dtypes.DataType] = [dtypes.int8]
    b4_allowed_dtypes: list[dtypes.DataType] = [dtypes.int4]

    @classmethod
    def get_base_config(
        cls,
        a_dtype: dtypes.DataType,
        b_dtype: dtypes.DataType,
        group_size: int,
        use_f16_accum: bool,
        use_fused_e8m0_scale: bool,
        gemm_type: GemmType,
        shape_k: int,
    ):
        has_raw_weight = a_dtype.num_bits == b_dtype.num_bits
        if a_dtype.num_bits == 16 or group_size == 0 and has_raw_weight:
            if use_f16_accum:
                return {
                    "block_shape": (128, 256, 1024 // a_dtype.num_bits),
                    "warp_shape": (128, 64, 512 // a_dtype.num_bits),
                }
            else:
                return {
                    "block_shape": (128, 256, 1024 // a_dtype.num_bits),
                    "warp_shape": (64, 64, 1024 // a_dtype.num_bits),
                }
        elif group_size == 0:
            return {
                "block_shape": (128, 256, 1024 // a_dtype.num_bits),
                "warp_shape": (128, 32, 1024 // a_dtype.num_bits),
            }
        elif group_size > 0:
            return {
                "block_shape": (64, 128, 1024 // a_dtype.num_bits),
                "warp_shape": (64, 32, 1024 // a_dtype.num_bits),
                "num_ctas_per_sm": 2,
            }

    @classmethod
    def get_config(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        gemm_type: GemmType = GemmType.DENSE,
        use_m_major_input_scale: bool = False,
    ):
        config = super().get_config(
            layer_config,
            shape_m,
            use_f16_accum=use_f16_accum,
            use_batch_invariant=use_batch_invariant,
            gemm_type=gemm_type,
            use_m_major_input_scale=use_m_major_input_scale,
        )
        if cls._should_use_decode_tile(layer_config, shape_m, use_f16_accum, use_batch_invariant, gemm_type):
            config = cls._get_decode_tile_config(config, layer_config, shape_m)

        grouped_weights = layer_config.is_group_weight_scale and not layer_config.is_group_input_scale
        if config["use_stream_k"] and grouped_weights and prefer_fast_group_promotion(layer_config):
            cls._fit_grouped_output_grid(config, layer_config, shape_m, gemm_type)
            cls._fit_grouped_k(config, layer_config, shape_m, gemm_type)

        tokens_per_expert = shape_m / (layer_config.num_experts or 1)
        block_m = config["block_shape"][0]
        config["evict_weights_first"] = tokens_per_expert <= block_m
        if gemm_type != GemmType.DENSE:
            config["evict_weights_first"] = tokens_per_expert <= block_m * 0.5 <= 8
        return config

    @classmethod
    def _fit_grouped_output_grid(
        cls, config: dict, layer_config: LayerConfig, shape_m: int, gemm_type: GemmType
    ) -> None:
        # A static K loop avoids a Stream-K reduction and variable-length
        # slices in the group scale promotion loop.
        block_m, block_n, block_k = config["block_shape"]
        if block_m < 64 or block_n < 128:
            return

        # Only the last wave normally needs a split. Keep Stream-K if the
        # grid already has several full waves or expert padding can add a wave.
        shape_n = layer_config.shape_n - layer_config.pad_shape_n
        blocks_m = ceil_div(shape_m, block_m)
        blocks_n = ceil_div(shape_n, block_n)
        extra_m = max(0, layer_config.num_experts - 1)
        num_sms = current_device.sm_count
        wave = num_sms * config["num_ctas_per_sm"]
        if not _has_short_stream_k_tail(
            layer_config, blocks_m * blocks_n, extra_m * blocks_n, block_k, wave, config["num_stages"]
        ):
            return

        k_iters = ceil_div(layer_config.shape_k - layer_config.pad_shape_k, block_k)
        # Two unrolled tail iterations can spill with the wide accumulator.
        # Halve both N tiles to keep four warps and fit a third CTA per SM.
        num_stages = 3
        for tile_n, ctas in ((block_n, 2), (block_n // 2, 3)):
            if tile_n == block_n and k_iters % num_stages > 1:
                continue
            blocks_n = ceil_div(shape_n, tile_n)
            # Count partially filled expert tiles against the wave budget.
            max_tiles = (blocks_m + extra_m) * blocks_n
            slots = round_up(max_tiles, num_sms * ctas)
            if blocks_m * blocks_n < max(wave, 0.75 * slots):
                continue

            block = (block_m, tile_n, block_k)
            warp = (block_m, tile_n // 4, block_k)
            smem = estimate_smem_size_layer(layer_config, block, gemm_type, num_stages, warp_shape=warp)
            if smem * ctas > cls.max_smem_size:
                continue
            config.update(
                block_shape=block,
                warp_shape=warp,
                num_stages=num_stages,
                num_ctas_per_sm=ctas,
                use_stream_k=False,
                num_sms=min(num_sms, ceil_div(max_tiles, ctas)),
            )
            return

    @classmethod
    def _can_pair_integer_groups(
        cls, config: dict, layer: LayerConfig, shape_m: int, gemm_type: GemmType, k_iters: int
    ) -> bool:
        if not layer.use_int_weight_scale:
            return False

        block_m, block_n, block_k = config["block_shape"]
        warp_n = config["warp_shape"][1]
        bits_per_lane = warp_n * block_k * layer.b_dtype.num_bits // 32
        if warp_n < 32:
            # On narrow warps only pair short loops loading a single word
            # per lane. Longer loops can lose throughput to register pressure.
            return bits_per_lane <= 32 and k_iters < 16
        if k_iters >= 8 * config["num_stages"]:
            return True

        # A single vector load per lane leaves room for pairing on shorter
        # loops. Require eight two-stage cycles after accounting for idle CTAs.
        if bits_per_lane > 128:
            return False
        blocks_m = cls.estimate_num_blocks_m(layer, shape_m, block_m, gemm_type)
        tiles = blocks_m * (layer.shape_n // block_n)
        slots = round_up(tiles, current_device.sm_count * config["num_ctas_per_sm"])
        return tiles * k_iters >= 16 * slots

    @classmethod
    def _fit_grouped_k(
        cls, config: dict, layer_config: LayerConfig, shape_m: int, gemm_type: GemmType
    ) -> None:
        # A warp applies the scale at every K tile boundary. A 128-byte
        # INT8 row avoids scaling two halves of the same group separately.
        block_m, block_n, block_k = config["block_shape"]
        warp_m, warp_n, warp_k = config["warp_shape"]
        group_k = layer_config.weight_scale_group_size
        if layer_config.a_dtype != dtypes.int8 or group_k < block_k:
            return
        tile_k = 2 * block_k
        if warp_k != block_k or layer_config.shape_k % tile_k:
            return

        ctas = config["num_ctas_per_sm"]
        stages = config["num_stages"]
        stream_k = config["use_stream_k"]
        valid_k = layer_config.shape_k - layer_config.pad_shape_k
        k_iters = valid_k // tile_k
        try_full_group = False
        if stream_k:
            # A small output grid can still fill the pipeline. Count K work
            # per resident CTA before discarding the wider loads.
            blocks_n = ceil_div(layer_config.shape_n - layer_config.pad_shape_n, block_n)
            tiles = ceil_div(shape_m, block_m) * blocks_n
            wave = current_device.sm_count * ctas
            stages = 2
            if group_k == block_k or tiles * k_iters < 3 * stages * wave:
                return
            # A deeper tile needs enough full waves to absorb the extra
            # pipeline work. Keep the existing small-M schedule otherwise.
            long_grid = tiles >= 2 * wave
            if block_m < 64 and not long_grid:
                return
            try_full_group = long_grid and k_iters // 2 >= 6 * stages

            if tiles < 0.75 * wave and warp_n >= 32:
                # Halving N can cover idle SMs while keeping all expert
                # tiles in one wave, or distribute whole groups more evenly.
                narrow_wave = current_device.sm_count * 3
                extra_tiles = max(0, layer_config.num_experts - 1) * blocks_n
                fits_one_wave = 2 * (tiles + extra_tiles) <= narrow_wave
                direct = fits_one_wave and 0.75 * current_device.sm_count <= tiles <= current_device.sm_count
                groups = tiles * ceil_div(valid_k, group_k)
                fewer_slots = round_up(2 * groups, narrow_wave) < 2 * round_up(groups, wave)
                better_split = group_k > tile_k and fewer_slots and 2 * tiles >= 0.75 * narrow_wave
                if direct or better_split:
                    block_n //= 2
                    warp_n //= 2
                    ctas = 3
                if direct:
                    stream_k = False
                    try_full_group = True
                    stages = 3
        elif group_k == block_k:
            if not cls._can_pair_integer_groups(config, layer_config, shape_m, gemm_type, k_iters):
                return
            if warp_n >= 32:
                stages = 2

        # Try a whole group first if shared memory permits the same CTA residency.
        candidates = [(tile_k, stages)]
        if try_full_group and group_k > tile_k and layer_config.shape_k % (2 * tile_k) == 0:
            candidates.insert(0, (2 * tile_k, 2))
        for depth, stages in candidates:
            block = (block_m, block_n, depth)
            warp = (warp_m, warp_n, depth)
            smem = estimate_smem_size_layer(layer_config, block, gemm_type, stages, warp_shape=warp)
            if smem * ctas > cls.max_smem_size:
                continue
            config.update(
                block_shape=block,
                warp_shape=warp,
                num_stages=stages,
                num_ctas_per_sm=ctas,
                use_stream_k=stream_k,
            )
            if not stream_k:
                # Bound live scale and operand registers when pairing groups.
                config["consumer_stage_unroll"] = 1 if stages == 2 and group_k == block_k else 2
            return

    @classmethod
    def _should_use_decode_tile(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool,
        use_batch_invariant: bool,
        gemm_type: GemmType,
    ) -> bool:
        group_size = layer_config.input_scale_group_size or layer_config.weight_scale_group_size
        shape_k = layer_config.shape_k
        is_dense_w4a16 = gemm_type == GemmType.DENSE and layer_config.a_dtype.num_bits == 16
        is_dense_w4a16 &= layer_config.b_dtype.num_bits == 4 and group_size == 128
        is_decode_size = (shape_m <= 16 and shape_k <= 5120) or (shape_m <= 32 and shape_k <= 4096)
        is_tile_aligned = layer_config.shape_n % 64 == 0 and shape_k % 128 == 0
        uses_default_math = not use_f16_accum and not use_batch_invariant
        is_sm80 = cls.sm_version == 80
        return is_sm80 and is_dense_w4a16 and is_decode_size and is_tile_aligned and uses_default_math

    @classmethod
    def _get_decode_tile_config(cls, config: dict, layer_config: LayerConfig, shape_m: int) -> dict:
        """Give each CTA one whole output tile for decode-size W4A16 GEMMs.

        Stream-K splits a tile's K range across CTAs, and every split adds a
        pipeline refill and a global-memory reduction: about 5 us on A100,
        while the weights of a 4096x4096 layer stream in about 6 us. A
        data-parallel grid of one wave is faster even when some SMs idle.
        Layers with K > 5120 keep Stream-K: their tiles are long enough to
        hide the reduction, and the data-parallel grid lost there.
        """
        num_sms = current_device.sm_count
        num_ctas_per_sm = 2
        max_num_tiles = num_sms * num_ctas_per_sm
        # At M <= 8 a tile is cheap, so fill every SM; at larger M a 128-column
        # tile pays off once it covers 55% of the SMs (56 tiles lost at N=7168).
        min_num_tiles = num_sms if shape_m <= 8 else math.ceil(0.55 * num_sms)

        shape_n = layer_config.shape_n
        one_wave_block_n = [
            block_n for block_n in (128, 64) if shape_n % block_n == 0 and shape_n // block_n <= max_num_tiles
        ]
        filling_block_n = [block_n for block_n in one_wave_block_n if shape_n // block_n >= min_num_tiles]
        if filling_block_n:
            block_n = filling_block_n[0]
        elif one_wave_block_n and shape_m <= 16:
            # Up to M = 16 a 64-column grid wins even when it fills under half the SMs.
            block_n = one_wave_block_n[-1]
        else:
            return config

        block_m = 8 if shape_m <= 8 else 16 if shape_m <= 16 else 32
        warp_n = 64
        block_k = 128
        warp_k = block_k * (block_n // warp_n) // 4
        block_shape = (block_m, block_n, block_k)
        warp_shape = (block_m, warp_n, warp_k)
        num_stages = 6 if block_n == 64 else 4

        smem_size = estimate_smem_size_layer(
            layer_config,
            block_shape,
            GemmType.DENSE,
            num_stages,
            warp_shape=warp_shape,
            output_chunk_rows=config.get("output_chunk_rows", 0),
        )
        if smem_size * num_ctas_per_sm > cls.max_smem_size:
            return config

        config = dict(config)
        config.update(
            block_shape=block_shape,
            warp_shape=warp_shape,
            use_stream_k=False,
            num_stages=num_stages,
            num_ctas_per_sm=num_ctas_per_sm,
            num_sms=ceil_div(shape_n // block_n, num_ctas_per_sm),
        )
        return config


class Sm86Heuristics(DeviceHeuristics):
    max_smem_size: int = 99 * 1024
    sm_version: int = 86
    b16_allowed_dtypes: list[dtypes.DataType] = [dtypes.float16, dtypes.bfloat16]
    b8_allowed_dtypes: list[dtypes.DataType] = [dtypes.int8]
    b4_allowed_dtypes: list[dtypes.DataType] = [dtypes.int4]

    @classmethod
    def get_config(
        cls,
        layer_config: LayerConfig,
        shape_m: int,
        use_f16_accum: bool = False,
        use_batch_invariant: bool = False,
        gemm_type: GemmType = GemmType.DENSE,
        use_m_major_input_scale: bool = False,
    ):
        config = super().get_config(
            layer_config, shape_m, use_f16_accum, use_batch_invariant, gemm_type, use_m_major_input_scale
        )
        if cls.sm_version // 10 != 8 or not config["use_stream_k"]:
            return config
        if layer_config.a_dtype not in (dtypes.int4, dtypes.int8) or layer_config.use_fused_e8m0_scale:
            return config
        if not layer_config.is_group_weight_scale or layer_config.is_group_input_scale:
            return config

        # Split eight N warps across two CTAs. Keep the same resident warp
        # count and let each CTA finish an output tile without a reduction.
        block_m, block_n, block_k = config["block_shape"]
        warp_m, warp_n, warp_k = config["warp_shape"]
        if block_n != 8 * warp_n or block_m != warp_m or block_k != warp_k:
            return config
        # Limit a 128-element K tile to two scale groups.
        max_k = min(block_k, 128)
        if block_m < 64 or layer_config.weight_scale_group_size < 64:
            return config
        blocks_n = ceil_div(layer_config.shape_n - layer_config.pad_shape_n, block_n)
        tiles = ceil_div(shape_m, block_m) * blocks_n
        extra_tiles = max(0, layer_config.num_experts - 1) * blocks_n
        wave = current_device.sm_count
        if tiles < 0.75 * round_up(tiles + extra_tiles, wave):
            return config
        if not _has_short_stream_k_tail(layer_config, tiles, extra_tiles, block_k, wave, 2):
            return config

        # Halve K if two CTAs would exceed the shared memory budget.
        min_k = 512 // layer_config.a_dtype.num_bits
        for tile_k in (max_k, max_k // 2):
            if tile_k < min_k:
                break
            stages = 3 if tile_k == min_k else 2
            block = (block_m, block_n // 2, tile_k)
            warp = (warp_m, warp_n, tile_k)
            size = estimate_smem_size_layer(layer_config, block, gemm_type, stages, warp_shape=warp)
            if size * 2 <= cls.max_smem_size:
                unroll = 2
                if tile_k < max_k and layer_config.weight_scale_group_size > tile_k:
                    # Avoid unrolling past the final scale-bearing K tiles.
                    k_iters = ceil_div(layer_config.shape_k - layer_config.pad_shape_k, tile_k)
                    unroll = (k_iters - 1) % stages + 1
                config.update(
                    block_shape=block,
                    warp_shape=warp,
                    use_stream_k=False,
                    num_sms=min(wave, tiles + extra_tiles),
                    num_ctas_per_sm=2,
                    num_stages=stages,
                    consumer_stage_unroll=unroll,
                )
                break
        return config

    @classmethod
    def get_base_config(
        cls,
        a_dtype: dtypes.DataType,
        b_dtype: dtypes.DataType,
        group_size: int,
        use_f16_accum: bool,
        use_fused_e8m0_scale: bool,
        gemm_type: GemmType,
        shape_k: int,
    ):
        if a_dtype.num_bits == 16 and use_f16_accum:
            num_stages = 3 if b_dtype.num_bits < 8 else 2
            return {
                "block_shape": (128, 256, 64),
                "warp_shape": (64, 64, 64),
                "num_stages": num_stages,
            }
        elif a_dtype.num_bits == 16 and not use_f16_accum:
            num_stages = 3 if b_dtype.num_bits < 8 else 2
            return {
                "block_shape": (128, 256, 64),
                "warp_shape": (64, 64, 64),
                "num_stages": num_stages,
            }
        elif use_fused_e8m0_scale:
            return {
                "block_shape": (128, 128, 512 // a_dtype.num_bits),
                "warp_shape": (128, 32, 512 // a_dtype.num_bits),
                "num_stages": 2,
                "num_warps_per_sm": 2,
            }
        elif group_size == 0 and a_dtype.num_bits == b_dtype.num_bits:
            return {
                "block_shape": (128, 256, 512 // a_dtype.num_bits),
                "warp_shape": (64, 64, 512 // a_dtype.num_bits),
                "num_stages": 2,
            }
        elif group_size == 0:
            return {
                "block_shape": (128, 256, 1024 // a_dtype.num_bits),
                "warp_shape": (128, 32, 1024 // a_dtype.num_bits),
                "num_stages": 2,
            }
        else:
            return {
                "block_shape": (64, 256, 1024 // a_dtype.num_bits),
                "warp_shape": (64, 32, 1024 // a_dtype.num_bits),
                "num_stages": 2,
            }


class Sm87Heuristics(Sm80Heuristics):
    sm_version: int = 87


class Sm89Heuristics(Sm86Heuristics):
    sm_version: int = 89
    b8_allowed_dtypes: list[dtypes.DataType] = [dtypes.int8, dtypes.float8e4m3, dtypes.float8e5m2]
