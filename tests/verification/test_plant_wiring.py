"""Checks that realize(lightmatter_2026_eight_ring_transmitter) feeds every leaf module of the plant and that the plant releases the controller's channels.

Read this first
---------------
:class:`ReferencePlant` is a Python slow-path plant (B worlds, one Python loop per tick) built only from PlantParams
and the public adapters of the leaf modules (laser, electrical, phase, optics, selfheat, thermal, sensing,
datapath). It runs the event order of mrm/core/timing.py (see docs/reference/HOW-A-RUN-WORKS.md, "Time moves in steps"), and it is the
worked example of how the leaf modules are wired. Several test benches extend or drive it
(tests/verification/test_ctrl_a_harness.py, test_ctrl_b_plant.py, test_ctrl_c_harness.py, and
tests/validation/test_replicas_static.py, which sets its state attributes directly), so its attribute names are an
interface: keep them.

The tests check: every builder accepts PlantParams; the released sensors match ControllerSpec.from_config (names,
dtypes, shapes) and pack into the flat ABI; heater power moves the ring by the R2 thermal resistance through the
thermal system; light is conserved along the bus; the monitor codes follow the drop power; the PD dark current
follows the thermal model's monitor_pd observer (a cross-module check); and the scenario's bias and laser signals
reach the plant.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from mrm import params
from mrm.control.api import ControllerSpec
from mrm.core import rng
from mrm.plant import electrical
from mrm.plant import optics
from mrm.plant import phase
from mrm.plant import selfheat
from mrm.plant import thermal
from mrm.plant.datapath import DatapathBank, DatapathHw
from mrm.plant.laser import LaserBank, LaserHw
from mrm.plant.sensing import MonitorBank, MonitorHw, TempSensorBank, TempSensorsHw, packing_device_fault_flags
from mrm.scenarios import registry as scenario_registry
from mrm.scenarios.generators import Scenario, assembly_constant
from mrm.units import C0


class ReferencePlant:
    """Python reference of one plant tick for B worlds (self-heating on, exact optics, interim or ROM thermal).

    Event order per plant interval [k, k+1) (as in docs/reference/HOW-A-RUN-WORKS.md, "Time moves in steps"): scenario signals at k
    and k+1 -> laser lines -> ones density -> bias DAC -> NRZ levels -> optics inputs at the previous ring temperature
    -> self-heating bounds -> data-activity heat (junction and driver) -> heater TCR split + heater DAC -> implicit
    thermal + self-heating step -> monitor / data path / temperature sensors. At a controller edge: release every sensor
    bank.
    """

    def __init__(self, pp, cfg, *, scenario=None, noise_seed: int = 11, scenario_seed: int = 5, pop_period: int = 1):
        self.pp = pp
        B, N, L = pp.batch, pp.n_rings, pp.n_lines
        self.B, self.N, self.L = B, N, L
        self.dt = float(pp.timing.dt_s)
        self.sys = sysm = pp.thermal.system
        assert sysm is not None, "realize() must assemble the thermal system (thermal_hook='auto')"
        # this reference implements the implicit self-heating path; with fidelity.self_heating off the plant runs
        # bus_propagate_nb at the previous ring temperatures and thermal_advance_b without absorbed power
        assert pp.flags.self_heating == 1, "ReferencePlant implements fidelity.self_heating: on only"
        self.phase = phase.PhaseParams.packing_ring_phase_parameters(pp)
        self.heater_p = electrical.HeaterDriverParams.assembly_driver_from_plant(pp)
        self.heater = electrical.HeaterBank(self.heater_p, initial_code=0)
        self.bias_p = electrical.BiasDacParams.assembly_bias_from_plant(pp)
        self.bias = electrical.BiasBank(self.bias_p, initial_code=0)
        self.sc = scenario_registry.assembly_scenario_from_config(cfg) if scenario is None else scenario
        agg_names = tuple(sysm.src_names[i] for i in sysm.aggressor_src)
        self.arr = self.sc.assembly_scenario_arrays(dt_s=self.dt, n_rings=N, n_lines=L, batch=B, seed=scenario_seed,
                                   aggressor_sites=agg_names)
        self.cache = self.arr.cache_draw_history()
        self.laser = LaserBank(LaserHw.assembly_laser_from_preset(pp), scenario_seeds=rng.assembly_world_seeds(scenario_seed, B),
                               time_compression=self.sc.time_compression)
        nseeds = rng.assembly_world_seeds(noise_seed, B)
        self.mon = MonitorBank(MonitorHw.assembly_monitor_from_plant(pp), nseeds, pop_period_ticks=pop_period)
        self.temps = TempSensorBank(TempSensorsHw.assembly_temperature_hardware_from_plant(pp), nseeds, pop_period_ticks=pop_period)
        self.dp = DatapathBank(DatapathHw.assembly_datapath_from_preset(pp), nseeds, pop_period_ticks=pop_period)
        self.noise_seeds = nseeds
        # thermal + self-heating state
        self.coef = sysm.physics_linear_hold_coefficients(self.dt)
        self.x = sysm.helper_zero_state(B)
        self.src_scale = np.ones((1, sysm.helper_source_count))
        self.p_prev = np.zeros((B, N))
        self.t_branch = np.full((B, N), -np.inf)          # reset protocol: start on the cold branch
        t_amb = self._sig(0, "thermal.t_base_k")[:, 0] + self._sig(0, "thermal.xpu_rise_k")[:, 0]
        self.t_ring = np.repeat(t_amb[:, None], N, axis=1)
        self.t_heater = self.t_ring.copy()
        self.t_obs = np.repeat(t_amb[:, None], sysm.helper_observer_count, axis=1)
        self.g_work = np.zeros((B, sysm.helper_observer_count))
        self.p_new = np.zeros((B, N))
        self.t_new = np.zeros((B, N))
        self.n_iter = np.zeros((B, N), np.int64)
        self.u_heater = np.zeros((B, N))
        # optics: one packed self-heating row per world (mrm.plant.optics.packing_build_self_heating_optical_state), with the bus segment
        # loss between rings (mrm.plant.phase.physics_bus_segment_power_transmission)
        lam0 = C0 / np.asarray(pp.laser.line_freq_hz, float)
        self.bus_t2 = phase.physics_bus_segment_power_transmission(pp)
        rows = []
        for b in range(B):
            out = self._optics_inputs(b, lam0[b], np.zeros(N), np.zeros(N))
            rows.append(optics.packing_build_self_heating_optical_state(
                np.full(L, 1e-3), out["phi0"], out["k2t"], out["k2d"], out["a0"], out["trt"], out["e0"], lam0[b],
                self.t_ring[b], np.ones(N) * 7e-11, 0.0, bus_order=pp.layout.bus_order, bus_t2=self.bus_t2[b],
                rb=np.asarray(pp.optics.backscatter_rb[b]), nrz={"p1": np.full(N, 0.5), "phi1": out["phi1"],
                                                                 "a1": out["a1"], "eta1": out["e1"]},
                ))
        self.packed_f = np.ascontiguousarray(np.stack([r[0] for r in rows]))
        self.packed_i = np.ascontiguousarray(np.stack([r[1] for r in rows]))
        self.p_max = np.zeros((B, N))
        self.d2p_max = np.zeros((B, N))
        self.dpdt_max = np.zeros((B, N))
        self.last = {}

    # ---------------------------------------------------------------------------------------------------------- helpers
    def _sig(self, k, name):
        return self.arr.assembly_signals_at_tick(int(k), self.cache)[name]

    def _optics_inputs(self, b, lam, v0, v1):
        phase_params = self.phase
        N, L = self.N, lam.shape[0]
        out = {n: np.zeros((N, L)) for n in ("phi0", "phi1", "a0", "a1", "e0", "e1", "k2t", "k2d", "trt")}
        out.update(shift=np.zeros((N, 2)), cj=np.zeros((N, 2)), rs=np.zeros((N, 2)), flags=np.zeros(N, np.int8))
        row = phase_params.helper_junction_table_row(b)
        phase.physics_evaluate_ring_optical_inputs(phase_params.ring[b], np.ascontiguousarray(lam), self.t_ring[b], self.t_heater[b],
                              np.ascontiguousarray(v0, dtype=float), np.ascontiguousarray(v1, dtype=float),
                              phase_params.grid, phase_params.dneff[row], phase_params.alpha_fca[row],
                              phase_params.capacitance[row], phase_params.r_series[row], out["phi0"], out["phi1"],
                              out["a0"], out["a1"], out["e0"], out["e1"], out["k2t"], out["k2d"], out["trt"],
                              out["shift"], out["cj"], out["rs"], out["flags"])
        return out

    # -------------------------------------------------------------------------------------- one plant interval [k, k+1)
    def tick(self, k: int, heater_cmd=None):
        pp, sysm, B, N = self.pp, self.sys, self.B, self.N
        ev0 = self.arr.assembly_signals_at_tick(int(k), self.cache)
        ev1 = self.arr.assembly_signals_at_tick(int(k) + 1, self.cache)
        # 1. laser lines at the module output, then the chip input (scenario: line enable, dfreq, power, input loss)
        f_hz, p_w = self.laser.physics_emit_tick(
            k,
            enable=ev0["laser.line_enable"],
            f_offset_hz=ev0["laser.dfreq_hz"],
            p_scale=10.0 ** (ev0["laser.power_delta_db"] / 10.0),
        )
        p_chip = (
            p_w * np.asarray(pp.laser.input_transmission) * 10.0 ** (-ev0["optical.input_loss_delta_db"] / 10.0)
        )
        lam = C0 / f_hz
        # 2. ones density of the traffic
        rho = self.dp.physics_transmit_bits(k, density=ev0["data.ones_density"], traffic_on=ev0["data.driver_enable"])
        # 3. bias DAC (the scenario owns tx.bias in lightmatter_2026_eight_ring_transmitter; z from the counter RNG, stream dac_bias)
        z = np.zeros((B, N))
        rng.assembly_normal_draws(z, self.noise_seeds, np.int64(rng.helper_stream_id("dac_bias")), np.int64(k), np.int64(0))
        v_set = ev0["tx.bias_v"]
        cmd_b = self.bias_p.physics_bias_code_for_voltage(np.where(np.isfinite(v_set), v_set, self.bias_p.v_min_v))
        bout = self.bias.physics_bias_tick(k, cmd=cmd_b, z=z, v_offset=ev0["tx.bias_offset_v"])
        # 4. junction levels of the two NRZ symbols: level 1 = the higher reverse voltage (assumed bit mapping)
        swing = np.asarray(pp.datapath.swing_pp_v) * ev0["data.swing_scale"]
        v_lo, v_hi, level_flags = np.zeros((B, N)), np.zeros((B, N)), np.zeros((B, N), np.int8)
        for b in range(B):
            electrical.physics_binary_voltage_levels_row(
                bout.v_avg[b],
                swing[b],
                int(pp.datapath.level_convention[b, 0]),
                electrical.JUNCTION_GRID_V_MIN,
                electrical.JUNCTION_GRID_V_MAX,
                v_lo[b],
                v_hi[b],
                level_flags[b],
            )
        # 5. optics inputs at the previous ring temperature, written into the self-heating rows (local R1 law)
        cj_eff = np.zeros((B, N))
        r_s = np.zeros((B, N))
        for b in range(B):
            out = self._optics_inputs(b, lam[b], v_lo[b], v_hi[b])
            r_s[b] = 0.5 * (out["rs"][:, 0] + out["rs"][:, 1])
            views = optics.packing_view_self_heating_optical_state(self.packed_f[b], self.packed_i[b])
            (
                p_in,
                t2,
                t2o,
                p1,
                phi0r,
                phi1r,
                _,
                _,
                a0,
                a1,
                e0,
                e1,
                psi,
                k2t,
                k2d,
                trt,
                dpl,
                tref,
                s0,
                beta,
                *_rest,
            ) = views
            p_in[:] = p_chip[b]
            p1[:] = rho[b]
            phi0r[:], phi1r[:] = out["phi0"], out["phi1"]
            a0[:], a1[:], e0[:], e1[:] = out["a0"], out["a1"], out["e0"], out["e1"]
            k2t[:], k2d[:], trt[:] = out["k2t"], out["k2d"], out["trt"]
            dpl[:] = 2.0 * math.pi * C0 * out["trt"] / (lam[b][None, :] ** 2)  # optics.physics_phase_sensitivity_to_resonance_shift
            rp = self.phase.ring[b]
            for n in range(N):
                tref[n] = self.t_ring[b, n]
                s0[n], beta[n] = phase.physics_rebase_thermal_tuning_coefficients(
                    self.t_ring[b, n], rp[n, phase.RP_S0], rp[n, phase.RP_BETA], rp[n, phase.RP_T0]
                )
            r = self.phase.helper_junction_table_row(b)
            electrical.physics_effective_swing_capacitance_row(
                v_lo[b],
                v_hi[b],
                self.phase.grid,
                self.phase.capacitance[r],
                rp[:, phase.RP_FILL],
                rp[:, phase.RP_LEN],
                cj_eff[b],
            )
            optics.physics_bound_absorbed_power_temperature_response(
                self.packed_f[b], self.packed_i[b], 50.0, self.p_max[b], self.d2p_max[b], self.dpdt_max[b]
            )
        # 6. thermal inputs: heater (held), junction and driver heat (held), aggressor (FOH), absorbed (implicit)
        u0 = np.zeros((B, sysm.helper_source_count))
        u1 = np.zeros((B, sysm.helper_source_count))
        pj, pd = np.zeros((B, N)), np.zeros((B, N))
        d = pp.datapath
        for b in range(B):
            en = (ev0["data.driver_enable"][b] >= 0.5).astype(float)
            electrical.physics_switching_heat_row(
                cj_eff[b],
                v_hi[b] - v_lo[b],
                float(d.bitrate_hz[b, 0]),
                ev0["data.transition_density"][b],
                en,
                r_s[b],
                np.asarray(d.driver_output_resistance_ohm[b]),
                np.asarray(d.driver_static_power_w[b]),
                np.asarray(d.driver_energy_per_transition_j[b]),
                0,
                pj[b],
                pd[b],
            )
        for u, ev in ((u0, ev0), (u1, ev1)):
            u[:, sysm.junction_src] = pj
            if sysm.driver_src.size:
                u[:, sysm.driver_src] = pd[:, : sysm.driver_src.size]
            if sysm.aggressor_src.size:
                u[:, sysm.aggressor_src] = ev["thermal.aggressor_w"]
            u[:, sysm.heater_src] = self.u_heater  # previous heater powers (lag one step, others)
            u[:, sysm.wg_src] = self.p_prev  # previous absorbed powers (ignored by the step)
        t_base_end = ev1["thermal.t_base_k"][:, 0] + ev1["thermal.xpu_rise_k"][:, 0]
        # 7. heater: implicit TCR split on the heater-resistor observer, then the DAC path (actuator limits from the
        #    driver hardware)
        a, c0, c1 = self.coef
        pre = np.zeros((B, N))
        g = np.zeros((B, N))
        for b in range(B):
            for n in range(N):
                pre[b, n], g[b, n] = thermal.physics_separate_known_heat_and_source_gain_for_observer(
                    self.x[b],
                    a[b],
                    c0[b],
                    c1[b],
                    sysm.lag_src,
                    sysm.obs_ptr,
                    int(sysm.heater_obs[n]),
                    int(sysm.heater_src[n]),
                    u0[b],
                    u1[b],
                    self.src_scale[0],
                )
        hout = self.heater.physics_heater_tick(k, heater_cmd, None, t_base_end[:, None] + pre, g)
        self.u_heater = hout.p_w.copy()
        u0[:, sysm.heater_src] = self.u_heater
        u1[:, sysm.heater_src] = self.u_heater
        # 8. implicit thermal + self-heating step; the optics walk runs inside (commit_fn)
        n_fail = selfheat.solver_coupled_temperatures(
            self.x,
            a,
            c0,
            c1,
            sysm.lag_src,
            sysm.lag_obs,
            sysm.lag_kind,
            sysm.opt_lags,
            sysm.obs_ptr,
            sysm.src_ring,
            sysm.ring_obs,
            np.asarray(pp.layout.bus_order),
            u0,
            u1,
            self.src_scale,
            t_base_end,
            self.p_prev,
            self.t_branch,
            optics.physics_absorbed_power_at_trial_temperature,
            optics.physics_commit_optics_at_solved_temperature,
            self.packed_f,
            self.packed_i,
            self.p_max,
            self.d2p_max,
            selfheat.DEFAULT_MAX_ITER,
            1e-9,
            1,
            self.g_work,
            self.t_obs,
            self.p_new,
            self.t_new,
            self.n_iter,
        )
        self.p_prev[:] = self.p_new
        self.t_branch[:] = self.t_new
        self.t_ring[:] = self.t_new
        self.t_heater[:] = self.t_obs[:, sysm.heater_obs]
        # 9. sensors of interval [k, k+1)
        out_r = np.stack(
            [
                optics.packing_view_self_heating_optical_state(self.packed_f[b], self.packed_i[b])[
                    optics.SELF_HEATING_VIEW_INDEX_RING_OUTPUTS
                ]
                for b in range(B)
            ]
        )  # (B, RING_OUTPUT_ROW_COUNT, N)
        out_rl = np.stack(
            [
                optics.packing_view_self_heating_optical_state(self.packed_f[b], self.packed_i[b])[
                    optics.SELF_HEATING_VIEW_INDEX_RING_LINE_OUTPUTS
                ]
                for b in range(B)
            ]
        )  # (B, RING_LINE_OUTPUT_ROW_COUNT, N, L)
        out_l = np.stack(
            [
                optics.packing_view_self_heating_optical_state(self.packed_f[b], self.packed_i[b])[
                    optics.SELF_HEATING_VIEW_INDEX_LASER_LINE_OUTPUTS
                ]
                for b in range(B)
            ]
        )  # (B, LASER_LINE_OUTPUT_ROW_COUNT, L)
        fault = packing_device_fault_flags(
            B,
            N,
            adc_drop=ev0["fault.adc_drop"],
            adc_stuck=ev0["fault.adc_stuck"],
            adc_saturate=ev0["fault.adc_saturate"],
            dac_glitch_codes=ev0["fault.dac_glitch_codes"],
        )
        p_bus = out_rl[:, optics.RING_LINE_OUTPUT_ROW_INPUT_POWER].sum(axis=2)  # (B, N) bus power
        self.mon.physics_sample_monitor_tick(
            k,
            p_pd_w=out_r[:, optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER],
            p_bg_w=p_bus,
            t_pd_k=self.t_obs[:, sysm.pd_obs],
            fault=fault,
            t_base_k=t_base_end,
        )
        line = np.asarray(pp.layout.ring_to_line)
        oma = (
            out_rl[:, optics.RING_LINE_OUTPUT_ROW_LEVEL_ONE_BUS_OUTPUT_POWER, np.arange(N), line]
            - out_rl[:, optics.RING_LINE_OUTPUT_ROW_LEVEL_ZERO_BUS_OUTPUT_POWER, np.arange(N), line]
        )
        self.dp.physics_accumulate_receiver_errors(k, np.abs(oma))
        self.temps.physics_sample_temperature_tick(k, self.t_obs[:, sysm.temp_obs])
        self.last = dict(
            p_chip=p_chip,
            lam=lam,
            rho=rho,
            dens=ev0["data.ones_density"],
            bias=bout,
            v_lo=v_lo,
            v_hi=v_hi,
            heater=hout,
            out_r=out_r,
            out_rl=out_rl,
            out_l=out_l,
            n_fail=n_fail,
            pj=pj,
            pd=pd,
            oma=oma,
        )
        return self.last

    # ---------------------------------------------------------------------------------------- controller edge at tick k
    def release(self, k: int):
        """Release every sensor bank at tick k (a controller edge).

        Kept as is on purpose: the bit-statistics sampler gets threshold 0, not the ``datapath.bitstat_threshold``
        actuator. Benches that need the actuator (tests/verification/test_ctrl_b_plant.py) override this method. The
        caller must call it once per controller period (``pop_period``), or the monitor FIFO overflows and ``latest``
        goes stale. The engine (mrm.sim.kernel.io_release_world_observation) uses the actuator threshold and releases at every edge."""
        rel = self.mon.io_release_samples(k)
        sensors, new = self.mon.packing_monitor_channels(rel)
        s2, n2 = self.temps.io_release_sensor_channels(k)
        sensors.update(s2)
        new.update(n2)
        last = self.last
        self.dp.physics_sample_monitor_window(k, self.mon, last["out_r"][:, optics.RING_OUTPUT_ROW_LEVEL_ONE_TOTAL_CLOCKWISE_DROP_POWER],
                                     last["out_r"][:, optics.RING_OUTPUT_ROW_LEVEL_ZERO_TOTAL_CLOCKWISE_DROP_POWER], np.zeros((self.B, self.N), np.int64),
                                     density=last["dens"],
                                     rin_per_hz=np.asarray(self.pp.laser.rin_per_hz).reshape(-1))
        s3, n3 = self.dp.io_release_lane_counts(k)
        sensors.update(s3)
        new.update(n3)
        sensors["tx.heater.applied"] = self.heater.io_latched_heater_codes.astype(np.uint16)
        sensors["tx.bias.applied"] = self.bias.io_latched_bias_codes.astype(np.uint16)
        new["tx.heater.applied"] = np.ones((self.B, self.N), bool)
        new["tx.bias.applied"] = np.ones((self.B, self.N), bool)
        return sensors, new


@pytest.fixture(scope="module")
def lightmatter_2026_setup():
    """(cfg, pp, spec, plant): lightmatter_2026_eight_ring_transmitter with 2 sampled worlds, its ControllerSpec and a ReferencePlant."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")       # missing-artefact fallbacks warn until the extraction lands
        cfg = params.io_load_device("lightmatter_2026_eight_ring_transmitter")
        pp = params.assembly_device_worlds(cfg, 2, seeds=7)
    spec = ControllerSpec.assembly_from_config(cfg, n_batch=2, nominal=cfg)
    plant = ReferencePlant(pp, cfg, pop_period=spec.period_ticks)
    return cfg, pp, spec, plant


def test_every_leaf_builds_from_plant_params(lightmatter_2026_setup):
    _, pp, _, plant = lightmatter_2026_setup
    assert plant.heater_p.law.shape == (pp.batch,)
    np.testing.assert_array_equal(plant.heater_p.r_cold_ohm, pp.heater.r_cold_ohm)
    # the transport delay of the thermal system rides on the heater FIFO (one owner per delay)
    lat = np.asarray(pp.timing.heater_latency_ticks).reshape(-1)
    td = np.rint(np.asarray(pp.thermal.system.transport_delay_s) / pp.timing.dt_s).astype(int)
    np.testing.assert_array_equal(plant.heater_p.latency_ticks, lat + td)
    assert plant.phase.ring.shape == (pp.batch, pp.n_rings, phase.N_RP)
    assert plant.mon.hw.device_seeds is not None


def test_released_sensors_match_the_controller_channels(lightmatter_2026_setup):
    _, pp, spec, plant = lightmatter_2026_setup
    for k in range(3 * spec.period_ticks):
        plant.tick(k)
    sensors, new = plant.release(3 * spec.period_ticks)
    dims = dict(spec.layout.dims)
    for name, ch in spec.channels.items():
        if ch.kind != "sensor":
            continue
        assert name in sensors, f"plant does not release {name}"
        shape = tuple(dims[s] if isinstance(s, str) else s for s in ch.shape)
        assert sensors[name].shape == shape, (name, sensors[name].shape, shape)
        assert np.dtype(sensors[name].dtype) == np.dtype(ch.dtype), (name, sensors[name].dtype, ch.dtype)
        assert name in new
    obs = spec.layout.packing_observations(3 * spec.period_ticks, sensors, new)
    assert obs.shape == (pp.batch, spec.layout.obs_size)
    # the monitor delivered every ADC sample of the period (M = ceil(period / ADC period))
    assert np.all(sensors["tx.monitor.count"] >= spec.period_ticks // pp.monitor.adc_period_ticks)


def test_heater_moves_the_ring_by_the_r2_resistance(lightmatter_2026_setup):
    cfg, pp0, spec, _ = lightmatter_2026_setup
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = params.assembly_device_worlds(cfg, 1, uncertainty="nominal", variation="off")
    # lasers and drivers off: with +4 dBm per line a ring heated by ~10 K reaches the line three channels blue of its
    # own (7.6 nm offset, 2.29 nm grid) and self-heats on it, and the data-activity heat (CV^2 f in the
    # junction, ~0.14 mW at 9.9 K/mW, plus ~4.5 mW of driver heat per ring) adds ~2 K; both are real but not this check
    dark = Scenario(name="dark", components=(assembly_constant("laser.line_enable", 0.0, absolute=True),
                                             assembly_constant("data.driver_enable", 0.0, absolute=True)))
    plant = ReferencePlant(pp, cfg, scenario=dark)
    code = np.full((1, pp.n_rings), 12000, np.int64)
    for k in range(400):
        out = plant.tick(k, heater_cmd=code if k == 0 else None)
    assert np.all(out["p_chip"] == 0.0)
    p_h = out["heater"].p_w[0]
    assert np.all(p_h > 1e-3) and np.all(p_h < 0.05)
    t_amb = 298.15
    rise = plant.t_ring[0] - t_amb
    z = pp.thermal.z_heater_ring_k_per_w[0]
    # interim model: after 400 us the fast and slow poles have settled; the 1-10 ms tail and the ms crosstalk have
    # not, so the rise is between (1 - tail share) Z P and Z P plus the neighbours' crosstalk (a few %)
    tail = float(np.asarray(pp.values["ring.thermal.tail_share_frac"]).ravel()[0])
    assert np.all(rise > 0.97 * (1.0 - tail) * z * p_h)
    assert np.all(rise < 1.05 * z * p_h)
    # the heater-resistor observer sits hotter than the ring by the heater_self_ratio construction (interim model)
    assert np.all(plant.t_heater[0] > plant.t_ring[0])


def test_light_is_conserved_along_the_bus(lightmatter_2026_setup):
    _, pp, _, plant = lightmatter_2026_setup
    out = plant.tick(1000)
    p_in = out["p_chip"]  # (B, L)
    p_out = out["out_l"][:, optics.LASER_LINE_OUTPUT_ROW_BUS_OUTPUT_POWER]
    drops = out["out_rl"][:, optics.RING_LINE_OUTPUT_ROW_CLOCKWISE_DROP_POWER].sum(axis=1) + out["out_rl"][
        :, optics.RING_LINE_OUTPUT_ROW_COUNTERCLOCKWISE_ADD_PORT_POWER
    ].sum(axis=1)
    loss = out["out_rl"][:, optics.RING_LINE_OUTPUT_ROW_INTRINSIC_LOSS_POWER].sum(axis=1) + out["out_rl"][
        :, optics.RING_LINE_OUTPUT_ROW_REFLECTED_POWER
    ].sum(axis=1)
    # the bus waveguide between rings: ring k's input is t2_k times the power that entered its segment
    t2 = plant.bus_t2[:, :, None]  # (B, N, 1)
    seg = (out["out_rl"][:, optics.RING_LINE_OUTPUT_ROW_INPUT_POWER] * (1.0 / t2 - 1.0)).sum(axis=1)
    assert np.all(seg > 0.0) and np.all(t2[:, np.asarray(pp.layout.bus_order)[1:]] < 1.0)
    np.testing.assert_allclose(p_out + drops + loss + seg, p_in, rtol=1e-9)
    absorbed = out["out_r"][:, optics.RING_OUTPUT_ROW_TOTAL_ABSORBED_POWER]
    assert np.all(absorbed <= out["out_r"][:, optics.RING_OUTPUT_ROW_TOTAL_INTRINSIC_LOSS_POWER] + 1e-18)


def test_monitor_codes_follow_the_drop_power(lightmatter_2026_setup):
    _, pp, spec, plant = lightmatter_2026_setup
    k0 = 2000
    for k in range(k0, k0 + spec.period_ticks):
        out = plant.tick(k)
    sensors, _ = plant.release(k0 + spec.period_ticks)
    cpw = plant.mon.hw.physics_optical_to_code_gain()
    want = cpw * out["out_r"][:, optics.RING_OUTPUT_ROW_TOTAL_CLOCKWISE_DROP_POWER]
    got = sensors["tx.monitor.latest"].astype(float)
    code_max = (1 << int(pp.monitor.adc_bits)) - 1
    clipped = want >= code_max
    # a ring that self-heated onto a line drives its drop current past the 40 uA full scale: the ADC clips and says so
    assert np.all(got[clipped] == code_max) and np.all(sensors["adc_overrange"][clipped])
    # otherwise the ideal code plus dark current, offsets, noise and latency: within 5 % + 30 codes
    ok = ~clipped
    assert np.all(np.abs(got[ok] - want[ok]) < 0.05 * want[ok] + 30.0)


def test_dark_current_follows_the_rom_pd_observer(lightmatter_2026_setup):
    """Heater power warms the monitor PD through the thermal system's monitor_pd observer, and the dark
    current follows the Arrhenius law at that temperature (mrm.plant.sensing)."""
    _, pp, _, plant = lightmatter_2026_setup
    sysm = pp.thermal.system
    u = np.zeros((pp.batch, sysm.helper_source_count))
    u[:, sysm.heater_src] = 0.02
    x = sysm.physics_steady_state(u)
    t_obs = sysm.physics_observer_temperatures(x, 298.15)
    t_pd = t_obs[:, sysm.pd_obs]
    assert np.all(t_pd > 298.15 + 1.0)
    hw = plant.mon.hw
    _, i_dark_hot = hw.physics_signal_and_dark_currents(np.zeros((pp.batch, pp.n_rings)), 0.0, t_pd)
    _, i_dark_cold = hw.physics_signal_and_dark_currents(np.zeros((pp.batch, pp.n_rings)), 0.0, np.full_like(t_pd, 298.15))
    ea = np.asarray(pp.monitor.dark_activation_j).reshape(-1, 1)
    kb = 1.380649e-23
    want = np.exp(-ea / kb * (1.0 / t_pd - 1.0 / 298.15))
    np.testing.assert_allclose(i_dark_hot / i_dark_cold, want, rtol=1e-9)


def test_scenario_bias_reaches_the_junction(lightmatter_2026_setup):
    _, pp, _, plant = lightmatter_2026_setup
    out = plant.tick(3000)
    v_avg = out["bias"].v_avg
    lsb = float(np.max(plant.bias_p.physics_bias_voltage_per_code))
    want = 1.05                                   # V, lightmatter_2026_eight_ring_transmitter scenario.bias_v (the printed relOMA optimum)
    noise = float(np.max(np.asarray(pp.bias_dac.noise_rms_codes))) * lsb
    assert np.all(np.abs(v_avg - want) < lsb + 6 * noise + 1e-12), v_avg
    swing = np.asarray(pp.datapath.swing_pp_v)
    np.testing.assert_allclose(out["v_hi"] - out["v_lo"], swing, rtol=1e-12)


def test_dac_glitch_offsets_the_dac_output_not_the_register():
    """Fault injection, dac_glitch: the scenario's fault.dac_glitch_codes (mask from mrm.plant.sensing.packing_device_fault_flags)
    adds codes to the code leaving the heater DAC FIFO for that tick; the latched register (applied codes) does not
    show it."""
    from mrm.plant.sensing import FAULT_DAC_GLITCH
    prm = electrical.HeaterDriverParams.assembly_driver_parameters(1, 2, 1e-6, law="voltage", v_full_scale_v=1.6, r_cold_ohm=45.4,
                                              tcr_per_k=1e-3, latency_s=0.0)
    bank = electrical.HeaterBank(prm, initial_code=1000)
    glitch = np.array([[500.0, 0.0]])
    fault = packing_device_fault_flags(1, 2, dac_glitch_codes=glitch)
    add = np.where(fault & FAULT_DAC_GLITCH, np.rint(glitch), 0).astype(np.int64)
    out = bank.physics_heater_tick(0, code_add=add)
    assert out.code_dac[0, 0] == 1500 and out.code_dac[0, 1] == 1000
    assert np.all(out.applied_codes == 1000)
    u_glitch = out.u[0, 0]
    out = bank.physics_heater_tick(1)
    assert out.code_dac[0, 0] == 1000 and out.u[0, 0] < u_glitch
    # clipped to the DAC range
    out = bank.physics_heater_tick(2, code_add=np.array([[-5000, 10 ** 6]], np.int64))
    assert out.code_dac[0, 0] == 0 and out.code_dac[0, 1] == (1 << prm.bits) - 1


def test_integrator_keys_reach_the_leaf_adapters(tmp_path):
    """Keys added at integration (plant_sensing requests) travel config -> PlantParams -> the from_plant_params
    adapters, and their absence keeps the module defaults."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = params.io_load_device("lightmatter_2026_eight_ring_transmitter", overrides=["datapath.link_loss_db=5.0", "datapath.rx_sensitivity_oma_dbm=-11.0",
                                            "datapath.bitstat_bw_ghz=20", "datapath.ber_ref=1e-12",
                                            "ring.monitor.baseline_ua=12.0", "ring.monitor.stuck_flagged=false",
                                            "ring.monitor.adc_mux.order=bank", "ring.heater.readback.present=true",
                                            "ring.heater.readback.noise_rms_codes=0.5",
                                            "ring.heater.readback.average=true"])
        pp = params.assembly_device_worlds(cfg, 2, seeds=1)
        base = params.assembly_device_worlds(params.io_load_device("lightmatter_2026_eight_ring_transmitter"), 2, seeds=1)
    dp = DatapathHw.assembly_datapath_from_preset(pp)
    np.testing.assert_allclose(dp.link_t, 10 ** (-0.5), rtol=1e-12)
    np.testing.assert_allclose(dp.oma_sens_w, 1e-3 * 10 ** (-1.1), rtol=1e-12)
    assert dp.bitstat_tau_s == pytest.approx(1.0 / (2 * math.pi * 20e9), rel=1e-12)
    dp0 = DatapathHw.assembly_datapath_from_preset(base)
    np.testing.assert_allclose(dp0.link_t, 10 ** (-0.3), rtol=1e-12)             # module default 3 dB
    mon = MonitorHw.assembly_monitor_from_plant(pp)
    assert mon.stuck_flagged == 0
    np.testing.assert_allclose(pp.monitor.baseline_a, 12e-6)
    assert pp.monitor.mux_order == "bank"
    from mrm.plant.sensing import ReadbackHw
    rb = ReadbackHw.assembly_readback_from_plant(pp)
    assert rb.adc_bits == 12 and rb.average == 1
    np.testing.assert_allclose(rb.noise_codes, 0.5)
    # absent dark-current activation energy realizes to the materials default (0.37 eV), not 0
    from pathlib import Path
    from mrm.materials import physics_dark_current_activation_energy
    mini = Path(__file__).resolve().parents[1] / "data" / "mini.yaml"
    text = "".join(ln for ln in mini.read_text().splitlines(keepends=True) if "dark_activation_ev" not in ln)
    (tmp_path / "mini_no_ea.yaml").write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp_t = params.assembly_device_worlds(params.io_load_device(str(tmp_path / "mini_no_ea.yaml")), 1, uncertainty="nominal",
                              variation="off", thermal_hook=None)
    np.testing.assert_allclose(pp_t.monitor.dark_activation_j, physics_dark_current_activation_energy() * 1.602176634e-19, rtol=1e-12)
    # temperature sensors carry their converter width and code-zero temperature
    assert int(base.temp_sensors.adc_bits[0]) == 12
    assert base.temp_sensors.code_zero_k[0] == pytest.approx(233.15)
    ts = TempSensorsHw.assembly_temperature_hardware_from_plant(base)
    assert int(ts.code_max[0]) == (1 << 12) - 1


_PRESETS = sorted(p.stem for p in (__import__("pathlib").Path(params.__file__).parent / "presets").glob("*.yaml"))


@pytest.mark.parametrize("preset", _PRESETS)
def test_every_preset_builds_every_leaf(preset):
    """Every shipped preset realizes into PlantParams that every leaf adapter accepts (sampled worlds, B = 3)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = params.io_load_device(preset)
        pp = params.assembly_device_worlds(cfg, 3, seeds=4)
    assert pp.thermal.system is not None
    phase_params = phase.PhaseParams.packing_ring_phase_parameters(pp)
    assert np.all(np.isfinite(phase_params.ring))
    hp = electrical.HeaterDriverParams.assembly_driver_from_plant(pp)
    electrical.BiasDacParams.assembly_bias_from_plant(pp)
    MonitorHw.assembly_monitor_from_plant(pp)
    TempSensorsHw.assembly_temperature_hardware_from_plant(pp)
    DatapathHw.assembly_datapath_from_preset(pp)
    LaserHw.assembly_laser_from_preset(pp)
    assert hp.law.shape == (3,)
    spec = ControllerSpec.assembly_from_config(cfg, n_batch=3, nominal=cfg)
    assert spec.period_ticks >= 1
    sc = scenario_registry.assembly_scenario_from_config(cfg)
    sc.assembly_scenario_arrays(dt_s=pp.timing.dt_s, n_rings=pp.n_rings, n_lines=pp.n_lines, batch=3,
               aggressor_sites=tuple(pp.thermal.system.src_names[i] for i in pp.thermal.system.aggressor_src))
