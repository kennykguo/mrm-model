# Realize the traffic generator and receiver settings for each world.
from __future__ import annotations

from typing import Any
from numpy.typing import ArrayLike
from numpy.typing import DTypeLike
from numpy.typing import NDArray
from mrm.params.realize import PlantParams
from dataclasses import dataclass
import math
import numpy as np
from mrm.core import rng
from mrm.core.timing import validation_duration_ticks
from mrm.plant.traffic.constants import (
    BER_REF_LIGHTMATTER_2026, BITSTAT_WINDOW_BITS_DEFAULT, ERROR_COUNT_PERIOD_S_LIGHTMATTER_2026, LIGHTMATTER_2026_LINK_LOSS_DB,
    LIGHTMATTER_2026_RX_SENS_OMA_DBM, PATTERN_NAMES,
)
from mrm.plant.traffic.patterns import (
    helper_finite_datapath_setting, helper_pattern_mode_and_order,
)
from mrm.plant.traffic.receiver import (
    physics_gaussian_margin_from_ber,
)


# Python API
# copy a scalar or per-world value into a (B,) array.
# axes - B = simulated worlds.
def helper_broadcast_world_values(
    x: ArrayLike,  # x = v (input units) - values to normalize to the requested device layout - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    name: str,  # name = name (1) - pattern mode or parameter identifier - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested numeric storage type - type DTypeLike
) -> (
    np.ndarray  # return = v (input units) - independent values in the requested dtype - type numeric ndarray, shape (B,)
):
    array = np.asarray(x, dtype=dtype).reshape(-1)
    # a shared scalar supplies the same setting to every world.
    if array.size == 1:
        return np.full(B, array[0], dtype=dtype)
    # any other length leaves at least one world without a defined setting.
    if array.size != B:
        raise ValueError(f"{name}: shape {np.shape(x)} is not scalar or (B={B},)")
    return array.copy()


# copy and broadcast an input into a contiguous (B, N) array.
# a 1-D input with N entries is per lane.
# otherwise it must have B entries and is per world.
# when B == N, pass (B, 1) explicitly for per-world values.
# axes - B = simulated worlds, N = rings or lanes.
def helper_broadcast_lane_values(
    x: ArrayLike,  # x = v (input units) - values to normalize to the requested device layout - type array-like, broadcast to (B,N)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    N: int,  # N = N (1) - number of lanes per device - type int scalar
    name: str,  # name = name (1) - pattern mode or parameter identifier - type str scalar
    dtype: DTypeLike = np.float64,  # dtype = dtype (1) - requested numeric storage type - type DTypeLike
) -> (
    np.ndarray  # return = v (input units) - contiguous values per device and lane - type numeric ndarray, shape (B,N)
):
    array = np.asarray(x, dtype=dtype)
    # interpret a vector of lane length along the last axis before broadcasting worlds.
    if array.ndim == 1:
        # a world vector instead needs a singleton lane axis.
        array = array.reshape(1, -1) if array.shape[0] == N else array.reshape(-1, 1)
    # broadcasting accepts a shared row or column while preserving the required lane layout.
    try:
        return np.ascontiguousarray(np.broadcast_to(array, (B, N))).copy()
    except ValueError:
        # report the parameter name when its shape cannot describe the simulated bank.
        raise ValueError(f"{name}: shape {np.shape(x)} does not broadcast to (B={B}, N={N})") from None


# Counter-RNG keys (B,) uint64 for per-world seeds and a stream (name or mrm.core.rng.Stream number).
# axes - B = simulated worlds.
def assembly_world_stream_keys(
    seeds: ArrayLike,  # seeds = seed (1) - seed or seeds for independent device noise streams - type array-like, broadcast to (B,)
    B: int,  # B = B (1) - number of simulated devices - type int scalar
    stream: str | int,  # stream = stream (1) - counter random stream name or index - type str | int
) -> (
    NDArray[np.uint64]  # return = keys (1) - counter random keys per world - type uint64 ndarray, shape (B,)
):
    seeds = helper_broadcast_world_values(seeds, B, "seeds", np.int64)
    # seed strings identify the same counter streams as their numeric identifiers.
    sid = rng.helper_stream_id(stream) if isinstance(stream, str) else int(stream)
    return np.array([rng.helper_world_stream_key(int(s), sid) for s in seeds], dtype=np.uint64)


# Realized data-path settings for B worlds and N lanes.
# build with `build` or `from_plant_params`.
@dataclass
class DatapathHw:

    B: int
    N: int
    dt_s: float                 # plant tick, s
    bitrate_hz: float           # line rate, bit/s
    bpt_i: int                  # bits per tick when integral, else -1
    bpt_f: float                # bits per tick, bitrate * dt (float)
    mode: int                   # PATTERN_*
    prbs_k: int                 # 0 unless mode == PATTERN_PRBS
    window_bits: int            # bit-statistics window, bits
    error_period_ticks: int     # 0 - error counter off
    error_latency_ticks: np.ndarray  # (B,) int64
    link_t: np.ndarray          # (B,) linear transmission TX bus output -> RX PD
    oma_sens_w: np.ndarray      # (B, N) sensitivity OMA at BER_ref, W
    q_ref: float
    ber_floor: float
    bitstat_tau_s: float        # sampler front-end time constant, s (1/(2 pi f_3dB))
    bitstat_noise_a_per_rt_hz: float | None = None  # sampler input noise density (None - the monitor's own)

    # bitrate_hz - line rate (LIGHTMATTER_2026 50 Gb/s, printed).
    # pattern_noise - a fidelity.pattern_noise name.
    # rx_sensitivity_oma_dbm - per lane (N,) or per world - default the worst LIGHTMATTER_2026 lane (-12.8 dBm, read-off).
    # link_loss_db - TX bus output -> RX PD (default 3 dB printed chip-to-chip - on-chip TX/RX path losses are not included, assumed 0).
    # bitstat_bw_hz - 3 dB bandwidth of the bit-rate monitor sampler (no Lightmatter value - default 16 GHz, the LIGHTMATTER_2025 RX AFE bandwidth (printed, simulated, 01), assumed to carry over).
    # bitstat_noise_a_per_rt_hz - one-sided input noise density of that sampler - None (default) reuses the slow monitor's ring.monitor.input_noise (assumed - a bit-rate TIA is usually noisier per root hertz, no data).
    # error_count_period_s None or 0 disables the error counter.
    # error_count_latency_s defaults to 0 here, while mrm.core.channels.ChannelHardware assumes 1 ms for the ChannelSpec - presets should set the key.
    # axes - B = simulated worlds, N = rings or lanes.
    @classmethod
    def assembly_datapath_hardware(
        cls: type[DatapathHw],  # cls = cls (1) - hardware record constructor - type type[DatapathHw]
        B: int,  # B = B (1) - number of simulated devices - type int scalar
        N: int,  # N = N (1) - number of lanes per device - type int scalar
        dt_s: float,  # dt_s = h (s) - duration of one plant tick - type float scalar
        *,
        bitrate_hz: float,  # bitrate_hz = R_bit (bits/s) - serial bit rate per lane - type float scalar
        pattern_noise: str = "off",  # pattern_noise = mode (1) - name of the traffic pattern model - type str scalar
        bitstat_window_bits: int = BITSTAT_WINDOW_BITS_DEFAULT,  # bitstat_window_bits = n_win (bits) - length of the monitor bit-statistics window - type int scalar
        error_count_period_s: float = ERROR_COUNT_PERIOD_S_LIGHTMATTER_2026,  # error_count_period_s = T_err (s) - duration of the receiver counting window - type float scalar
        error_count_latency_s: ArrayLike = 0.0,  # error_count_latency_s = d_err (s) - delivery delay after a counting window closes - type array-like, broadcast to (B,)
        rx_sensitivity_oma_dbm: ArrayLike = LIGHTMATTER_2026_RX_SENS_OMA_DBM["worst"],  # rx_sensitivity_oma_dbm = OMA_sens (dBm) - receiver sensitivity at the reference BER - type array-like, broadcast to (B,N)
        ber_ref: float = BER_REF_LIGHTMATTER_2026,  # ber_ref = BER_ref (1) - reference error probability for receiver sensitivity - type float scalar
        link_loss_db: ArrayLike = LIGHTMATTER_2026_LINK_LOSS_DB,  # link_loss_db = L_link (dB) - optical loss between transmitter and receiver - type array-like, broadcast to (B,)
        ber_floor: float = 0.0,  # ber_floor = BER_min (1) - minimum modeled receiver error probability - type float scalar
        bitstat_bw_hz: float = 16e9,  # bitstat_bw_hz = BW (Hz) - receiver bandwidth used for bit statistics - type float scalar
        bitstat_noise_a_per_rt_hz: float | None = None,  # bitstat_noise_a_per_rt_hz = i_n (A/sqrt(Hz)) - optional input current noise density - type float | None
    ) -> (
        DatapathHw  # return = hardware (mixed units) - pattern timing and receiver measurement settings - type DatapathHw
    ):
        dt = float(dt_s)
        r = float(bitrate_hz)
        # a finite positive line rate is required to convert ticks to bit counts.
        if not (math.isfinite(r) and r > 0.0):
            raise ValueError("bitrate_hz must be finite and > 0")
        # rate times tick duration gives bits per interval including fractional bits.
        bpt = r * dt
        # use integer counting only when roundoff accounts for the entire fractional part.
        bpt_i = int(round(bpt)) if abs(bpt - round(bpt)) <= 1e-9 * max(bpt, 1.0) else -1
        mode, k = helper_pattern_mode_and_order(pattern_noise)
        # quantize an enabled counting interval to whole simulation ticks.
        if error_count_period_s:
            per = validation_duration_ticks(float(error_count_period_s), dt, "datapath.error_count_period_s",
                                   allow_zero=False)
        else:
            # zero disables the error-count sampling clock.
            per = 0
        lat = helper_broadcast_world_values(error_count_latency_s, B, "error_count_latency_s")
        lat_t = np.array([validation_duration_ticks(float(x), dt, "datapath.error_count_latency_s") for x in lat], np.int64)
        sens = helper_broadcast_lane_values(rx_sensitivity_oma_dbm, B, N, "rx_sensitivity_oma_dbm")
        # convert link loss from decibels into the transmitted power fraction.
        link = 10.0 ** (-helper_broadcast_world_values(link_loss_db, B, "link_loss_db") / 10.0)
        # an empty window cannot measure a threshold crossing.
        if int(bitstat_window_bits) < 1:
            raise ValueError("bitstat_window_bits must be >= 1")
        # the floor must be a probability below random guessing.
        if not 0.0 <= ber_floor < 0.5:
            raise ValueError("ber_floor must be in [0, 0.5)")
        # the RMS noise calculation needs a positive finite measurement bandwidth.
        if not (math.isfinite(float(bitstat_bw_hz)) and float(bitstat_bw_hz) > 0.0):
            raise ValueError("bitstat_bw_hz must be finite and > 0")
        # a spectral noise amplitude is a nonnegative magnitude.
        if bitstat_noise_a_per_rt_hz is not None and not float(bitstat_noise_a_per_rt_hz) >= 0.0:
            raise ValueError("bitstat_noise_a_per_rt_hz must be >= 0")
        # store the derived clocks and receiver scales together so all lanes use the same conventions.
        return cls(B=int(B), N=int(N), dt_s=dt, bitrate_hz=r, bpt_i=bpt_i, bpt_f=bpt, mode=mode, prbs_k=k,
                   window_bits=int(bitstat_window_bits), error_period_ticks=int(per), error_latency_ticks=lat_t,
                   link_t=link, oma_sens_w=1e-3 * 10.0 ** (sens / 10.0), q_ref=physics_gaussian_margin_from_ber(ber_ref),
                   ber_floor=float(ber_floor), bitstat_tau_s=1.0 / (2.0 * math.pi * float(bitstat_bw_hz)),
                   bitstat_noise_a_per_rt_hz=(None if bitstat_noise_a_per_rt_hz is None
                                              else float(bitstat_noise_a_per_rt_hz)))


    # from PlantParams.
    # datapath.bitrate_hz is a shared setting - use the first world's value.
    # bitstat_window_bits=0 selects the default window.
    # error_count_period_ticks=0 selects the LIGHTMATTER_2026 period of 2.0 s.
    # timing.error_count_latency_ticks sets count delivery delay.
    # flags.pattern_noise enables pattern noise.
    # DatapathParams supplies rx_sensitivity_oma_w, ber_ref, link_transmission, and ber_floor.
    # it also supplies bitstat_bw_hz and bitstat_noise_a_per_rt_hz.
    # convert the corresponding dBm, dB, GHz, and pA/sqrt(Hz) config values to SI.
    # a field left nan (key absent) keeps the module default of `build`.
    # ber_ref, ber_floor, the sampler bandwidth and noise are settings of one instrument, so the first world's value is used.
    # Keyword arguments override everything.
    @classmethod
    def assembly_datapath_from_preset(
        cls: type[DatapathHw],  # cls = cls (1) - hardware record constructor - type type[DatapathHw]
        pp: PlantParams,  # pp = params (mixed units) - realized optical link and data-path parameters - type PlantParams
        **kw: Any,  # kw = overrides (mixed units) - named hardware settings that override the preset - type Any
    ) -> (
        DatapathHw  # return = hardware (mixed units) - pattern timing and receiver measurement settings - type DatapathHw
    ):
        d, t = pp.datapath, pp.timing
        dt = float(t.dt_s)
        br = np.asarray(d.bitrate_hz, dtype=float).reshape(-1)
        # the line rate is needed to translate elapsed time into transmitted bits.
        if not np.all(np.isfinite(br)):
            raise ValueError("datapath.bitrate_gbps is needed for the data path")
        # convert the realized bit rate and converter delays into the hardware builder’s units.
        args = dict(bitrate_hz=float(br[0]), pattern_noise=PATTERN_NAMES[int(pp.flags.pattern_noise)],
                    bitstat_window_bits=int(d.bitstat_window_bits) or BITSTAT_WINDOW_BITS_DEFAULT,
                    error_count_period_s=(int(d.error_count_period_ticks) * dt if d.error_count_period_ticks
                                          else ERROR_COUNT_PERIOD_S_LIGHTMATTER_2026),
                    error_count_latency_s=np.asarray(t.error_count_latency_ticks).reshape(-1) * dt)

        sens = helper_finite_datapath_setting(d, "rx_sensitivity_oma_w")
        # the preset expresses sensitivity as power but the hardware builder takes dBm.
        if sens is not None:
            # reference one milliwatt when converting watts to dBm.
            args["rx_sensitivity_oma_dbm"] = 10.0 * np.log10(sens / 1e-3)      # W -> dBm
        link = helper_finite_datapath_setting(d, "link_transmission")
        # link transmission is a power fraction so attenuation has the opposite logarithmic sign.
        if link is not None:
            args["link_loss_db"] = -10.0 * np.log10(link.reshape(-1))          # transmission -> dB loss
        # copy optional scalar measurement settings only when supplied by the realized preset.
        for name, arg in (("ber_ref", "ber_ref"), ("ber_floor", "ber_floor"), ("bitstat_bw_hz", "bitstat_bw_hz"),
                          ("bitstat_noise_a_per_rt_hz", "bitstat_noise_a_per_rt_hz")):
            v = helper_finite_datapath_setting(d, name)
            # a missing setting retains the builder’s documented default.
            if v is not None:
                args[arg] = float(v.reshape(-1)[0])
        # explicit caller overrides take precedence over realized parameter values.
        args.update(kw)
        return cls.assembly_datapath_hardware(int(pp.batch), int(pp.n_rings), dt, **args)


    # BER (B, N) at a transmitter OMA (W, broadcast to (B, N)) (vectorized `physics_receiver_bit_error_probability`).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_lane_error_probabilities(
        self: DatapathHw,  # self = state (mixed units) - receiver sensitivity and link transmission per device - type DatapathHw
        oma_tx_w: ArrayLike,  # oma_tx_w = OMA_tx (W) - optical modulation amplitude at the transmitter - type array-like, broadcast to (B,N)
    ) -> (
        NDArray[np.float64]  # return = BER (1) - bit error probability - type float64 ndarray, shape (B,N)
    ):
        from scipy.special import erfc
        # link transmission converts launched modulation amplitude into received modulation amplitude.
        received_oma_w = helper_broadcast_lane_values(oma_tx_w, self.B, self.N, "oma_tx_w") * self.link_t[:, None]
        # q is the reference margin times received amplitude divided by sensitivity.
        q = self.q_ref * received_oma_w / self.oma_sens_w
        # integrate the Gaussian tail beyond q standard deviations, or use equal odds at zero signal.
        bit_error_rate = np.where(received_oma_w > 0, 0.5 * erfc(q / math.sqrt(2.0)), 0.5)
        # clamp the predicted probability to the configured bit-error floor.
        return np.maximum(bit_error_rate, self.ber_floor)
