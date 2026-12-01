# Maintain and deliver sampled optical monitor readings.
from __future__ import annotations

from numpy.typing import ArrayLike
from numpy.typing import NDArray
from typing import NamedTuple
from mrm.core.timing import helper_delay_queue_capacity
import numpy as np
from mrm.plant.sensors.constants import (
    NSF, NSI, PW_DARK_T0,
)
from mrm.plant.sensors.monitor_hardware import (
    MonitorHw,
)
from mrm.plant.sensors.monitor_samples import (
    io_release_monitor_samples, physics_monitor_level_statistics_row,
)
from mrm.plant.sensors.monitor_step import (
    physics_monitor_bank_tick, physics_parallel_monitor_bank_tick,
)
from mrm.plant.sensors.settings import (
    assembly_sensor_stream_keys, helper_adc_storage_type, packing_ring_parameter_array,
    packing_world_parameter_array,
)


# hold monitor samples released at one controller update.
# arrays are copies and can be retained.
# latest is held between deliveries.
# new, valid, and overrange describe the current release.
# use count to identify the valid portion of each ring's sample block.
class MonitorRelease(NamedTuple):
    samples: np.ndarray       # (B, N, M) codes, valid in [:count]
    sample_ticks: np.ndarray  # (B, N, M) int64
    count: np.ndarray         # (B, N) int32
    latest: np.ndarray        # (B, N) held code
    valid: np.ndarray         # (B, N) bool (monitor_valid)
    overrange: np.ndarray     # (B, N) bool (adc_overrange)
    new: np.ndarray           # (B, N) bool - at least one sample since the last release
    lost: int                 # samples dropped because more than M arrived


# State and stepping of N monitor channels in B worlds.
# Usage - -
# hw = MonitorHw.assembly_monitor_hardware(B, N, 1e-6, responsivity_a_per_w=0.95, adc_full_scale_a=40e-6, ...)
# bank = MonitorBank(hw, noise_seeds=rng.batch_seeds(7, B), device_seeds=pp.seeds['device'], m_max=M, pop_period_ticks=controller_period)
# bank.physics_sample_monitor_tick(k, p_pd_w, p_bg_w, t_pd_k)   # once per plant interval [k, k+1), in order
# rel = bank.io_release_samples(edge_tick)          # at each controller edge (step (2) of the event order, timing.py)
# sensors, new = bank.packing_monitor_channels(rel)      # tx.monitor.* / monitor_valid / adc_overrange dicts
# m_max defaults to ceil(pop_period_ticks / ADC period), the most samples one release can see.
# device_seeds defaults to hw.device_seeds (set by MonitorHw.assembly_monitor_from_plant), else 0 for every world.
class MonitorBank:

    # allocate analog state, noise streams and released sample storage for the monitor bank.
    # axes - B = simulated worlds.
    def __init__(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        hw: MonitorHw,  # hw = hardware (mixed units) - sensor calibration, channel layout and timings - type MonitorHw
        noise_seeds: ArrayLike,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,)
        device_seeds: ArrayLike | None = None,  # device_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,) or None
        m_max: int | None = None,  # m_max = M (samples) - maximum samples retained per release window - type int scalar or None
        pop_period_ticks: int = 1,  # pop_period_ticks = d_pop (ticks) - interval between controller reads - type int scalar
        prefix: str = "tx.monitor",  # prefix = name (1) - controller channel identifier - type str scalar
        valid_name: str = "monitor_valid",  # valid_name = name (1) - controller channel identifier - type str scalar
        overrange_name: str = "adc_overrange",  # overrange_name = name (1) - controller channel identifier - type str scalar
    ) -> (
        None  # return = None - initialize the installed hardware and its sampling state - type None
    ):
        self.hw = hw
        B, N = hw.B, hw.N
        self.prefix, self.valid_name, self.overrange_name = prefix, valid_name, overrange_name
        pop = max(int(pop_period_ticks), 1)
        # default M - the most samples one release can see (ceil of the release period over the ADC period)
        self.m_max = int(m_max) if m_max is not None else max(1, -(-pop // hw.period_ticks))
        # at least one release slot is needed to hold a valid sample.
        if self.m_max < 1:
            raise ValueError("m_max must be >= 1")
        # use the available device seed to keep converter mismatch fixed across noise resets.
        if device_seeds is None:
            device_seeds = hw.device_seeds        # from_plant_params carries pp.seeds['device']
        # derive device mismatch separately from the per-run measurement noise.
        dev = np.zeros(B, np.int64) if device_seeds is None else packing_world_parameter_array(device_seeds, B, "device_seeds", np.int64)
        # stable device keys keep conversion thresholds fixed across trajectories.
        self.key_dnl = assembly_sensor_stream_keys(dev, B, hw.stream + "_dnl")
        cap = helper_delay_queue_capacity(int(hw.latency_ticks.max()), hw.period_ticks, pop)
        # allocate separate pending values, release ticks and queue bookkeeping for each ring.
        self.fv = np.zeros((B, N, cap), np.int64)
        self.fr = np.zeros((B, N, cap), np.int64)
        self.fm = np.zeros((B, N, 2), np.int64)
        J = hw.fl_coef.shape[1]
        self.sf = np.zeros((B, N, NSF))
        self.si = np.zeros((B, N, NSI), np.int64)
        # retain the pole state and filtered contribution between conversions.
        self.fx = np.zeros((B, N, J))
        self.fc = np.zeros((B, N, J))
        self.out_sampled = np.zeros((B, N), np.int8)
        dtype = helper_adc_storage_type(hw.adc_bits)
        self._samples = np.zeros((B, N, self.m_max), np.int64)
        self._ticks = np.zeros((B, N, self.m_max), np.int64)
        # reserve counts and latest-sample status for release at controller edges.
        self._count = np.zeros((B, N), np.int64)
        self._latest = np.zeros((B, N), np.int64)
        self._valid = np.ones((B, N), np.bool_)
        self._over = np.zeros((B, N), np.bool_)
        self._new = np.zeros((B, N), np.bool_)
        self._dtype = dtype
        # reuse zero selector and fault rows for the common fault-free path.
        self._zeros_i8 = np.zeros((B, N), np.int8)
        self._zeros_i64 = np.zeros((B, N), np.int64)
        self.fifo_lost = 0               # samples lost because release() was called less often than pop_period_ticks
        self.assembly_reset_sensor_state(noise_seeds)


    # clear sensor state and queued samples, and optionally reset the noise keys.
    # device offsets and quantizer errors keep their device seed.
    # a noise reset does not resample hardware.
    # axes - B = simulated worlds.
    def assembly_reset_sensor_state(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        noise_seeds: ArrayLike | None = None,  # noise_seeds = s (1) - per-world seed for the requested random process - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - clear sampled history and optionally replace noise streams - type None
    ):
        B = self.hw.B
        # replace stochastic streams only when the caller requests new noise seeds.
        if noise_seeds is not None:
            self.key_adc = assembly_sensor_stream_keys(noise_seeds, B, self.hw.stream)
            self.key_shot = assembly_sensor_stream_keys(noise_seeds, B, "shot_noise")
        self.sf[:] = 0.0
        self.si[:] = 0
        self.fx[:] = 0.0
        self.fc[:] = 0.0
        # an empty FIFO prevents samples from the previous run leaking into this one.
        self.fm[:] = 0
        self._samples[:] = 0
        self._ticks[:] = 0
        self._latest[:] = 0
        self._count[:] = 0
        self._valid[:] = True
        # clear held overrange and freshness flags before the first new conversion.
        self._over[:] = False
        self._new[:] = False
        self.out_sampled[:] = 0
        self.fifo_lost = 0


    # Integrate interval [k, k+1).
    # p_pd_w and p_bg_w use W, and t_pd_k uses K.
    # by default, t_pd_k equals the dark-current reference temperature.
    # t_adc_k uses K and defaults to hw.physics_converter_reference_temperature(t_pd_k, t_base_k).
    # adc_ref_site selects monitor_pd or package_base.
    # t_base_k defaults to T_ref, or the package base plus XPU rise at edge k+1.
    # pga_select is an integer index, and fault holds int8 FAULT_* masks.
    # all broadcast to (B, N).
    # returns out_sampled (B, N) int8 (a view).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_sample_monitor_tick(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        k: int,  # k = k (ticks) - start of the plant interval or noise update edge - type int scalar
        p_pd_w: ArrayLike,  # p_pd_w = P_PD (W) - optical power reaching the monitor diode - type array-like, broadcast to (B,N)
        p_bg_w: ArrayLike = 0.0,  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type array-like, broadcast to (B,N)
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type array-like, broadcast to (B,N) or None
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type array-like, broadcast to (B,N) or None
        pga_select: ArrayLike | None = None,  # pga_select = i_g (1) - programmable amplifier gain index - type array-like, broadcast to (B,N) or None
        fault: ArrayLike | None = None,  # fault = fault (1) - hardware fault bit mask - type array-like, broadcast to (B,N) or None
        parallel: bool = False,  # parallel = parallel (1) - use an independent execution lane for each world - type bool scalar
        t_base_k: ArrayLike | None = None,  # t_base_k = T_base (K) - shared package reference temperature - type array-like, broadcast to (B,) or None
    ) -> (
        NDArray[np.int8]  # return = sampled (1) - conversion status by channel for this tick - type int8 ndarray, shape (B,N)
    ):
        hw = self.hw
        B, N = hw.B, hw.N
        drop_power_w = packing_ring_parameter_array(p_pd_w, B, N, "p_pd_w")
        background_power_w = packing_ring_parameter_array(p_bg_w, B, N, "p_bg_w")
        # use the calibrated dark-current temperature when no diode temperature is supplied.
        pd_temp_k = (np.ascontiguousarray(np.broadcast_to(hw.pw[:, PW_DARK_T0][:, None], (B, N))) if t_pd_k is None
                else packing_ring_parameter_array(t_pd_k, B, N, "t_pd_k"))
        # choose the hardware reference site unless a converter temperature is supplied directly.
        adc_temp_k = hw.physics_converter_reference_temperature(pd_temp_k, t_base_k) if t_adc_k is None else packing_ring_parameter_array(t_adc_k, B, N, "t_adc_k")
        # default to the first gain setting for every ring.
        pga_selection = self._zeros_i64 if pga_select is None else packing_ring_parameter_array(pga_select, B, N, "pga_select", np.int64)
        # an absent fault mask enables normal conversion for every ring.
        fault_bits = self._zeros_i8 if fault is None else packing_ring_parameter_array(fault, B, N, "fault", np.int8)
        # both kernels evolve the same device states, with independent worlds eligible for parallel execution.
        tick_kernel = physics_parallel_monitor_bank_tick if parallel else physics_monitor_bank_tick
        tick_kernel(np.int64(k), drop_power_w, background_power_w, pd_temp_k, adc_temp_k, pga_selection, fault_bits,
            hw.pr, hw.pw, hw.latency_ticks, hw.phase, hw.pga_gains,
           hw.fl_coef, hw.afe_type, hw.window_ticks, hw.period_ticks, hw.code_max, hw.shot_on, hw.stuck_flagged,
           hw.slot_base, self.key_adc, self.key_shot, self.key_dnl, self.sf, self.si, self.fx, self.fc, self.fv,
           self.fr, self.fm, self.out_sampled)
        # a status above one indicates that a conversion could not enter its release queue.
        if self.out_sampled.max() > 1:
            # count sampled channels whose result code reports a lost FIFO entry.
            self.fifo_lost += int(np.count_nonzero(self.out_sampled == 2))
        return self.out_sampled


    # return ready monitor samples as independent arrays at tick now.
    # release before the controller step.
    # copied arrays remain valid after later releases reuse bank buffers.
    def io_release_samples(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        now: int,  # now = k_now (ticks) - controller edge at which samples become visible - type int scalar
    ) -> (
        MonitorRelease  # return = samples (mixed units) - release-window codes with timestamps, counts and converter flags - type MonitorRelease
    ):
        lost = io_release_monitor_samples(np.int64(now), self.hw.latency_ticks, self.fv, self.fr, self.fm, self._samples,
                               self._ticks, self._count, self._latest, self._valid, self._over, self._new)
        # copy outputs - later releases reuse the bank buffers
        return MonitorRelease(self._samples.astype(self._dtype), self._ticks.copy(), self._count.astype(np.int32),
                              self._latest.astype(self._dtype), self._valid.copy(), self._over.copy(),
                              self._new.copy(), int(lost))


    # return (sensor_values, new_flags) using the configured channel names.
    # sample and latest flags mark delivery.
    # count, validity, and overrange flags update at every release, even when no sample arrives.
    def packing_monitor_channels(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        rel: MonitorRelease,  # rel = samples (mixed units) - released codes, sample times, counts and validity - type MonitorRelease
    ) -> tuple[
        dict,  # return[0] = channels (channel units) - released values keyed by controller channel name - type dict
        dict,  # return[1] = new (1) - per-channel freshness flags - type dict
    ]:
        p = self.prefix
        always = np.ones_like(rel.new)
        sensors = {f"{p}.samples": rel.samples, f"{p}.sample_ticks": rel.sample_ticks, f"{p}.count": rel.count,
                   f"{p}.latest": rel.latest, self.valid_name: rel.valid, self.overrange_name: rel.overrange}
        new = {f"{p}.samples": rel.new, f"{p}.sample_ticks": rel.new, f"{p}.count": always, f"{p}.latest": rel.new,
               self.valid_name: always, self.overrange_name: always}
        return (
            sensors,
            new,
        )


    # (mu1, mu0, sig1, sig0) (B, N) codes of the two NRZ levels for the bit-statistics sampler (`physics_monitor_level_statistics_row`).
    # noise_a_per_rt_hz - input noise density of the bit-rate sampler front end (one-sided, A/sqrt(Hz)) - None uses the monitor's own input_noise_a_per_rt_hz.
    # rin_per_hz - laser RIN (1/Hz, scalar or (B,)) seen at the sampler bandwidth.
    # t_adc_k / t_base_k as in `tick`.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_binary_level_statistics(
        self: MonitorBank,  # self = bank (mixed units) - detector, converter and sample history - type MonitorBank
        p1_w: ArrayLike,  # p1_w = P_1 (W) - drop power at data level one - type array-like, broadcast to (B,N)
        p0_w: ArrayLike,  # p0_w = P_0 (W) - drop power at data level zero - type array-like, broadcast to (B,N)
        p_bg_w: ArrayLike = 0.0,  # p_bg_w = P_bg (W) - background optical power before stray-light coupling - type array-like, broadcast to (B,N)
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature used for dark current - type array-like, broadcast to (B,N) or None
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter reference temperature used for gain drift - type array-like, broadcast to (B,N) or None
        pga_select: ArrayLike | None = None,  # pga_select = i_g (1) - programmable amplifier gain index - type array-like, broadcast to (B,N) or None
        tau_s: float = 0.0,  # tau_s = tau (s) - first-order analog front-end time constant - type float scalar
        noise_a_per_rt_hz: float | None = None,  # noise_a_per_rt_hz = i_n (A/sqrt(Hz)) - input-referred white current noise amplitude density - type float scalar or None
        rin_per_hz: ArrayLike = 0.0,  # rin_per_hz = S_RIN (1/Hz) - relative laser intensity noise density - type array-like, broadcast to (B,)
        t_base_k: ArrayLike | None = None,  # t_base_k = T_base (K) - shared package reference temperature - type array-like, broadcast to (B,) or None
    ) -> tuple[
        NDArray[np.float64],  # return[0] = mu_1 (codes) - mean high-level code - type float64 ndarray, shape (B,N)
        NDArray[np.float64],  # return[1] = mu_0 (codes) - mean low-level code - type float64 ndarray, shape (B,N)
        NDArray[np.float64],  # return[2] = sigma_1 (codes) - RMS high-level noise - type float64 ndarray, shape (B,N)
        NDArray[np.float64],  # return[3] = sigma_0 (codes) - RMS low-level noise - type float64 ndarray, shape (B,N)
    ]:
        hw = self.hw
        B, N = hw.B, hw.N
        p1 = packing_ring_parameter_array(p1_w, B, N, "p1_w")
        p0 = packing_ring_parameter_array(p0_w, B, N, "p0_w")
        pb = packing_ring_parameter_array(p_bg_w, B, N, "p_bg_w")
        # use each world's calibrated diode reference temperature when no actual temperature is available.
        t_pd = (np.ascontiguousarray(np.broadcast_to(hw.pw[:, PW_DARK_T0][:, None], (B, N))) if t_pd_k is None
                else packing_ring_parameter_array(t_pd_k, B, N, "t_pd_k"))
        # select ADC temperature at the physical reference site unless explicitly overridden.
        t_adc = hw.physics_converter_reference_temperature(t_pd, t_base_k) if t_adc_k is None else packing_ring_parameter_array(t_adc_k, B, N, "t_adc_k")
        # use the first programmable gain when no selector was given.
        sel = self._zeros_i64 if pga_select is None else packing_ring_parameter_array(pga_select, B, N, "pga_select", np.int64)
        # square the input-referred noise amplitude to get a one-sided power spectral density.
        s_tia = -1.0 if noise_a_per_rt_hz is None else float(noise_a_per_rt_hz) ** 2
        rin = packing_world_parameter_array(rin_per_hz, B, "rin_per_hz")
        out = [np.zeros((B, N)) for _ in range(4)]
        # evaluate both data levels with each world's own gains, noise and thermal conditions.
        for b in range(B):
            physics_monitor_level_statistics_row(p1[b], p0[b], pb[b], t_pd[b], t_adc[b], sel[b], hw.pr[b], hw.pw[b],
                                    hw.pga_gains, hw.shot_on, float(tau_s), out[0][b], out[1][b], out[2][b],
                                    out[3][b], s_tia, float(rin[b]))
        # retain separate mean and standard deviation arrays for both binary levels.
        return tuple(out)
