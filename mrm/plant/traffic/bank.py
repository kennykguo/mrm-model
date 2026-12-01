# Advance the counters and deliver the completed bit statistics.
from __future__ import annotations

from numpy.typing import ArrayLike
from mrm.plant.sensing import MonitorBank
from numpy.typing import NDArray
from mrm.core.timing import helper_delay_queue_capacity
import numpy as np
from mrm.core import rng
from mrm.plant.traffic.constants import (
    PATTERN_PRBS, PRBS_TABLE_MAX_K, SLOT_PRBS_PHASE,
)
from mrm.plant.traffic.counts import (
    io_release_error_counts, physics_accumulate_lane_errors,
)
from mrm.plant.traffic.hardware import (
    DatapathHw, assembly_world_stream_keys, helper_broadcast_lane_values,
)
from mrm.plant.traffic.monitor import (
    physics_monitor_bit_windows,
)
from mrm.plant.traffic.patterns import (
    cache_prbs_count_table,
)
from mrm.plant.traffic.transmission import (
    physics_transmit_patterns,
)


# hold pattern, bit-statistics, and error-counter state for B worlds and N lanes.
# call pattern before optics, then errors with the resulting transmitter OMA.
# at a controller edge, call bitstat with monitor level means/noise and the scenario density, then release the channels.
# pattern and bitstat return views of reusable buffers.
# release copies values that a controller can retain.
class DatapathBank:

    # allocate per-lane pattern state, counter queues and monitor-window measurements.
    # axes - B = simulated worlds.
    def __init__(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        hw: DatapathHw,  # hw = hardware (mixed units) - pattern timing and receiver measurement settings - type DatapathHw
        noise_seeds: ArrayLike,  # noise_seeds = seed (1) - seed or seeds for independent device noise streams - type array-like, broadcast to (B,)
        pop_period_ticks: int = 1,  # pop_period_ticks = T_pop (ticks) - maximum interval between readouts used to size queues - type int scalar
    ) -> (
        None  # return = None - allocate lane counters and queues - type None
    ):
        self.hw = hw
        B, N = hw.B, hw.N
        # only a tabulated PRBS needs a packed cycle and prefix counts.
        if hw.mode == PATTERN_PRBS and hw.prbs_k <= PRBS_TABLE_MAX_K:
            self.words, self.pre, self.period = cache_prbs_count_table(hw.prbs_k)
        else:
            # zero period selects the non-tabulated counting path.
            self.words, self.pre, self.period = np.zeros(1, np.int64), np.zeros(2, np.int64), 0
        per = hw.error_period_ticks
        cap = helper_delay_queue_capacity(int(hw.error_latency_ticks.max()), max(per, 1), max(int(pop_period_ticks), 1))
        self.fv = np.zeros((B, N, cap), np.int64)
        # store a delivery tick beside each queued error count.
        self.fr = np.zeros((B, N, cap), np.int64)
        self.fm = np.zeros((B, N, 2), np.int64)
        self.lam = np.zeros((B, N))
        self.bitpos = np.zeros((B, N), np.int64)
        self.ones_acc = np.zeros((B, N), np.int64)
        self.bits_acc = np.zeros((B, N), np.int64)
        # keep delivered errors distinct from the unfinished window’s Poisson mean.
        self.err_latest = np.zeros((B, N), np.int64)
        self.err_valid = np.zeros((B, N), np.bool_)
        self.err_new_tick = np.zeros((B, N), np.bool_)
        self.n1 = np.zeros((B, N), np.int64)
        self.nb = np.zeros((B, N), np.int64)
        self.rho = np.zeros((B, N))
        # keep level-resolved threshold counts alongside their sum.
        self.bs_above = np.zeros((B, N), np.int64)
        self.bs_n1 = np.zeros((B, N), np.int64)
        self.bs_a1 = np.zeros((B, N), np.int64)
        self.bs_a0 = np.zeros((B, N), np.int64)
        self.bs_new = False
        self._on = np.ones((B, N), np.bool_)
        # initialize sequence phases and counter streams using this device’s noise seeds.
        self.assembly_reset_lane_counters(noise_seeds)


    # Clear the state - PRBS start phases are drawn per lane from the pattern stream (tick 0, its own slot).
    # axes - B = simulated worlds.
    def assembly_reset_lane_counters(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        noise_seeds: ArrayLike | None = None,  # noise_seeds = seed (1) - seed or seeds for independent device noise streams - type array-like, broadcast to (B,) or None
    ) -> (
        None  # return = None - clear measurements and initialize pattern phases - type None
    ):
        hw = self.hw
        # a new seed replaces the counter streams while an ordinary reset retains them.
        if noise_seeds is not None:
            self.key_pattern = assembly_world_stream_keys(noise_seeds, hw.B, "pattern")
            self.key_dp = assembly_world_stream_keys(noise_seeds, hw.B, "datapath")
        self.lam[:] = 0.0
        self.fm[:] = 0
        self.ones_acc[:] = 0
        self.bits_acc[:] = 0
        # clear stale receiver measurements from the preceding run.
        self.err_latest[:] = 0
        self.err_valid[:] = False
        self.err_new_tick[:] = False
        self.n1[:] = 0
        self.nb[:] = 0
        self.rho[:] = 0.0
        # the comparator window starts without any counted crossings.
        self.bs_above[:] = 0
        self.bs_n1[:] = 0
        self.bs_a1[:] = 0
        self.bs_a0[:] = 0
        self.bs_new = False
        self.bitpos[:] = 0
        # only a repeating sequence needs an initial phase inside its period.
        if self.period > 0:
            # independent devices use independently keyed pattern draws.
            for b in range(hw.B):
                # each lane may start at a different phase even within the same device.
                for n in range(hw.N):
                    u = rng.helper_uniform_draw(self.key_pattern[b], n, 0, SLOT_PRBS_PHASE)
                    # map the uniform draw to a valid discrete bit position.
                    self.bitpos[b, n] = int(u * self.period)


    # return the ones density used by optics for tick interval [k, k+1).
    # also accumulate tx.ones_count and tx.bits.
    # density is the scenario's data.ones_density.
    # traffic_on is boolean or turns on at values >= 0.5.
    # when off, count no bits but retain the scenario
    # density for optical averaging.
    # the returned (B, N) array reuses an internal buffer.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_transmit_bits(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
        density: ArrayLike = 0.5,  # density = rho (1) - requested fraction of level-one bits - type array-like, broadcast to (B,N)
        traffic_on: ArrayLike | None = None,  # traffic_on = enabled (1) - lane enable mask - type array-like, broadcast to (B,N) or None
    ) -> (
        NDArray[np.float64]  # return = rho_eff (1) - ones density presented to the optical model - type float64 ndarray, shape (B,N)
    ):
        hw = self.hw
        scenario_density = helper_broadcast_lane_values(density, hw.B, hw.N, "density")
        # an omitted enable mask means all lanes transmit.
        if traffic_on is None:
            traffic_enabled = self._on
        else:
            # a supplied mask can enable individual lanes or whole devices.
            traffic_setting = np.asarray(traffic_on)
            # use an all-enabled shortcut only for a scalar true setting.
            traffic_enabled = (helper_broadcast_lane_values(traffic_setting, hw.B, hw.N, "traffic_on",
                np.bool_) if traffic_setting.dtype == np.bool_
                  else helper_broadcast_lane_values(traffic_setting, hw.B, hw.N, "traffic_on") >= 0.5)
        physics_transmit_patterns(np.int64(k), hw.mode, hw.bpt_i, hw.bpt_f, scenario_density, traffic_enabled, self.words,
            self.pre, self.period,
                     self.key_pattern, self.bitpos, self.n1, self.nb, self.rho)
        # accumulate transmitted ones per lane across windows.
        self.ones_acc += self.n1
        # accumulate the matching number of transmitted bits for the density denominator.
        self.bits_acc += self.nb
        # expose the realized density immediately so optics uses the transmitted pattern this tick.
        return self.rho


    # accumulate expected errors for interval [k, k+1) after the optical calculation.
    # oma_tx_w uses W at the transmitter output.
    # multiply BER by the bit count from the most recent pattern call.
    # the hardware counting period and latency determine when a sampled count reaches the controller.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_accumulate_receiver_errors(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        k: int,  # k = k (ticks) - index of the transmitted bit interval - type int scalar
        oma_tx_w: ArrayLike,  # oma_tx_w = OMA_tx (W) - optical modulation amplitude at the transmitter - type array-like, broadcast to (B,N)
    ) -> (
        None  # return = None - accumulate expected errors and queue completed windows - type None
    ):
        hw = self.hw
        transmitted_oma_w = helper_broadcast_lane_values(oma_tx_w, hw.B, hw.N, "oma_tx_w")
        physics_accumulate_lane_errors(np.int64(k), transmitted_oma_w, self.nb, hw.link_t, hw.oma_sens_w, hw.q_ref, hw.ber_floor,
                    hw.error_period_ticks, hw.error_latency_ticks, self.key_dp, self.lam, self.fv, self.fr, self.fm,
                    self.err_new_tick)


    # Draw datapath.bitstat_above (B, N) at controller edge `edge`.
    # density - the scenario's data.ones_density of the last interval (what `pattern` was given), not the ones density it returned (`physics_monitor_bit_window_for_world`).
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_sample_threshold_window(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        edge: int,  # edge = k (ticks) - measurement or transmission event tick - type int scalar
        mu1: ArrayLike,  # mu1 = mu (codes) - mean unrounded monitor reading - type array-like, broadcast to (B,N)
        mu0: ArrayLike,  # mu0 = mu (codes) - mean unrounded monitor reading - type array-like, broadcast to (B,N)
        sig1: ArrayLike,  # sig1 = sigma (codes) - RMS noise of the unrounded monitor reading - type array-like, broadcast to (B,N)
        sig0: ArrayLike,  # sig0 = sigma (codes) - RMS noise of the unrounded monitor reading - type array-like, broadcast to (B,N)
        thr: ArrayLike,  # thr = c_thr (codes) - threshold applied to rounded monitor codes - type array-like, broadcast to (B,N)
        density: ArrayLike = 0.5,  # density = rho (1) - requested fraction of level-one bits - type array-like, broadcast to (B,N)
    ) -> (
        NDArray[np.int64]  # return = n_above (samples) - total threshold crossings in the bit window - type int64 ndarray, shape (B,N)
    ):
        hw = self.hw
        B, N = hw.B, hw.N
        sampler_inputs = [helper_broadcast_lane_values(x, B, N, nm) for x, nm in ((mu1, "mu1"), (mu0, "mu0"), (sig1, "sig1"), (sig0, "sig0"),
                                                (thr, "thr"), (density, "density"))]
        physics_monitor_bit_windows(np.int64(edge), hw.window_bits, hw.mode, sampler_inputs[5], sampler_inputs[0],
            sampler_inputs[1], sampler_inputs[2], sampler_inputs[3], sampler_inputs[4], self.words,
                       self.pre, self.period, self.bitpos, self.key_dp, self.bs_above, self.bs_n1, self.bs_a1,
                       self.bs_a0)
        self.bs_new = True
        return self.bs_above


    # `bitstat` with the level codes computed by a mrm.plant.sensing.MonitorBank from the per-level PD powers p1_w / p0_w (W - optics RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER / RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER) through this sampler's bandwidth.
    # rin_per_hz - the laser RIN (pp.laser.rin_per_hz, (B,) or scalar), which the sampler sees over its whole bandwidth.
    # t_adc_k / t_base_k - the ADC reference temperature, as in MonitorBank.physics_sample_monitor_tick.
    # axes - B = simulated worlds, N = rings or lanes.
    def physics_sample_monitor_window(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        edge: int,  # edge = k (ticks) - measurement or transmission event tick - type int scalar
        monitor: MonitorBank,  # monitor = monitor (mixed units) - monitor front end supplying level means and noise - type MonitorBank
        p1_w: ArrayLike,  # p1_w = P_PD (W) - monitor input power at the indicated data level - type array-like, broadcast to (B,N)
        p0_w: ArrayLike,  # p0_w = P_PD (W) - monitor input power at the indicated data level - type array-like, broadcast to (B,N)
        thr: ArrayLike,  # thr = c_thr (codes) - threshold applied to rounded monitor codes - type array-like, broadcast to (B,N)
        density: ArrayLike = 0.5,  # density = rho (1) - requested fraction of level-one bits - type array-like, broadcast to (B,N)
        p_bg_w: ArrayLike = 0.0,  # p_bg_w = P_bg (W) - optical background power at the detector - type array-like, broadcast to (B,N)
        t_pd_k: ArrayLike | None = None,  # t_pd_k = T_PD (K) - photodiode temperature - type array-like, broadcast to (B,N) or None
        t_adc_k: ArrayLike | None = None,  # t_adc_k = T_ADC (K) - converter temperature - type array-like, broadcast to (B,N) or None
        pga_select: ArrayLike | None = None,  # pga_select = g_sel (codes) - monitor gain setting - type array-like, broadcast to (B,N) or None
        rin_per_hz: ArrayLike = 0.0,  # rin_per_hz = RIN (1/Hz) - relative intensity noise spectral density - type array-like, broadcast to (B,N)
        t_base_k: ArrayLike | None = None,  # t_base_k = T_base (K) - package temperature used by the monitor model - type array-like, broadcast to (B,) or None
    ) -> (
        NDArray[np.int64]  # return = n_above (samples) - total threshold crossings in the bit window - type int64 ndarray, shape (B,N)
    ):
        mu1, mu0, s1, s0 = monitor.physics_binary_level_statistics(p1_w, p0_w, p_bg_w, t_pd_k, t_adc_k, pga_select,
                                               tau_s=self.hw.bitstat_tau_s,
                                               noise_a_per_rt_hz=self.hw.bitstat_noise_a_per_rt_hz,
                                               rin_per_hz=rin_per_hz, t_base_k=t_base_k)
        return self.physics_sample_threshold_window(edge, mu1, mu0, s1, s0, thr, density)


    # return data-path channel values and new flags at controller edge now.
    # ones and total bits are sums since the previous release and are reset afterward.
    # error_count holds the last delivered count.
    # error_count_valid marks a delivery at this release.
    # bitstat_above holds the last sampler window and is new only when bitstat ran.
    # returned channel arrays are copies.
    def io_release_lane_counts(
        self: DatapathBank,  # self = state (mixed units) - lane counters, traffic settings and pending error reports - type DatapathBank
        now: int,  # now = k (ticks) - measurement or transmission event tick - type int scalar
    ) -> tuple[
        dict,  # return[0] = y (channel units) - count snapshots keyed by channel - type dict
        dict,  # return[1] = new (1) - delivery flags keyed by channel - type dict
    ]:
        io_release_error_counts(np.int64(now), self.fv, self.fr, self.fm, self.err_latest, self.err_valid)
        B, N = self.hw.B, self.hw.N
        always = np.ones((B, N), np.bool_)
        sensors = {"tx.ones_count": self.ones_acc.copy(), "tx.bits": self.bits_acc.copy(),
                   "datapath.bitstat_above": self.bs_above.astype(np.int32),
                   "rx.error_count": self.err_latest.copy(), "rx.error_count_valid": self.err_valid.copy()}
        new = {"tx.ones_count": always, "tx.bits": always,
               "datapath.bitstat_above": np.full((B, N), self.bs_new, np.bool_),
               "rx.error_count": self.err_valid.copy(), "rx.error_count_valid": always}
        self.ones_acc[:] = 0
        # the returned counts are snapshots and the next release starts a fresh interval.
        self.bits_acc[:] = 0
        self.bs_new = False
        return (
            sensors,
            new,
        )
