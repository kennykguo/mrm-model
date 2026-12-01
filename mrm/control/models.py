# build small-signal ring-control models around a nominal operating point.
# a LinearModel with matrices A, B, C, D and loop delay.
# inputs are heater DAC codes and an additive ring-temperature disturbance in K.
# outputs are monitor ADC codes and detuning in m.
# static_point first solves the bank at a target detuning.
# finite differences give local slopes.
# _model_for_ring combines those slopes with thermal states and heater dynamics.
# linearize_bank builds one model per ring from one bank solve.
# units are SI unless labelled codes.
# delta=lambda_res-lambda_line, with lambda_res averaged over the NRZ levels.
# positive delta puts the resonance at longer wavelength than the fixed laser.
# on the self-locking flank, warming reduces optical absorption.
# this negative feedback reduces heater-to-detuning gain.
# StaticPoint.selfheat_factor gives that reduction factor.
# the default target maximizes nominal OMA among points passing the optical stability criterion.
# it is not a fixed fraction of transmission.
# model_nominal knowledge permits the unsampled model, realized with uncertainty='nominal' and variation='off'.
# NominalView removes experiment seeds and scenario disturbances before realization.
# g26's default line_grid/ring_to_line tokens do not grant this model.
# experiments must add the token.
# plain Config and explicit PlantParams are also accepted for verification and the Truth-fed oracle.
# a registered controller must not pass sampled parameters through those verification entry points.
# combine command latency and mean measurement age on the heater-input path.
# LinearModel.delayed includes fractional delay with past inputs as extra states.
# measurement_age_ticks accounts for ADC integration, converter latency, controller/ADC phase, and mux staggering.
# see _model_for_ring for the feedback equations and delay_discretize for the held-input delay model.
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from mrm.control.design_models.conditions import (
    Conditions,
    OperatingPoint,
    _ring_temperature_for,
    bank_optics,
    conditions_from_config,
    resonance_detuning_m,
)
from mrm.control.design_models.equilibrium import (
    StaticPoint,
    static_point,
)
from mrm.core.device_inputs import helper_design_fingerprint
from mrm.control.design_models.knowledge import (
    KNOWLEDGE_TOKEN,
    _cfg_si,
    _model_config,
    check_knowledge,
    nominal_plant_params,
)
from mrm.control.design_models.optical_target import (
    _heater_t_for,
    oma_curve,
    oma_optimal_detuning,
)
from mrm.control.design_models.response import (
    LinearModel,
    delay_discretize,
    discretize_zoh,
    measurement_age_ticks,
)
from mrm.control.knowledge import KnowledgeError

__all__ = [
    'Conditions',
    'KNOWLEDGE_TOKEN',
    'KnowledgeError',
    'LinearModel',
    'OperatingPoint',
    'StaticPoint',
    '_cfg_si',
    '_heater_t_for',
    '_model_config',
    '_ring_temperature_for',
    'bank_optics',
    'check_knowledge',
    'conditions_from_config',
    'delay_discretize',
    'discretize_zoh',
    'linearize',
    'linearize_bank',
    'measurement_age_ticks',
    'nominal_plant_params',
    'oma_curve',
    'oma_optimal_detuning',
    'resonance_detuning_m',
    'ring_block_lags',
    'static_point',
]


# map the grouped states of ring n's own thermal block (`_ring_thermal_block` order) to the plant's lags.
# return lag_index (k,), residue (k,) in K/W, and source (k,).
# source 0 means heater, and source 1 means waveguide.
# for rest or steady initialization, grouped state i equals x[lag_index[i]]/residue[i].
# lags with the same source and tau evolve in proportion to their residues.
# the ring observer's lag is chosen when it exists.
def ring_block_lags(pp, b: int, n: int):
    sysm = pp.thermal.system
    bb = b if sysm.helper_world_count > 1 else 0
    obs = [int(sysm.ring_obs[n]), int(sysm.heater_obs[n])]
    src = [int(sysm.heater_src[n]), int(sysm.wg_src[n])]
    groups: dict[tuple[int, float], list[int]] = {}
    for m in range(sysm.helper_lag_count):
        if int(sysm.lag_obs[m]) not in obs or int(sysm.lag_src[m]) not in src:
            continue
        r = float(sysm.res_k_per_w[bb, m])
        if r == 0.0:
            continue
        s = src.index(int(sysm.lag_src[m]))
        groups.setdefault((s, float(np.round(sysm.taus_s[bb, m], 15))), []).append(m)
    keys = sorted(groups, key=lambda kv: (kv[0], kv[1]))
    idx, res, srcs = [], [], []
    for key in keys:
        ms = groups[key]
        ring_first = [m for m in ms if int(sysm.lag_obs[m]) == obs[0]] or ms
        m = ring_first[0]
        idx.append(m)
        res.append(float(sysm.res_k_per_w[bb, m]))
        srcs.append(key[0])
    return np.array(idx, np.int64), np.array(res), np.array(srcs, np.int64)


# form a minimal ring/heater thermal block with heater and waveguide sources.
# lags with the same source and tau share one state z.
# that state satisfies dz/dt=(u_src-z)/tau exactly.
# each observer reads sum(r*z).
# returns (A, B (k, 2), C (2, k), poles).
def _ring_thermal_block(pp, b, n):
    from mrm.plant.thermal import physics_thermal_state_space
    sysm = pp.thermal.system
    obs = [int(sysm.ring_obs[n]), int(sysm.heater_obs[n])]
    src = [int(sysm.heater_src[n]), int(sysm.wg_src[n])]
    A, Bm, C, _ = physics_thermal_state_space(sysm, b if sysm.helper_world_count > 1 else 0, obs=obs, src=src)
    tau = -1.0 / np.diag(A)
    groups: dict[tuple[int, float], list[int]] = {}
    for m in range(A.shape[0]):
        s = int(np.argmax(np.abs(Bm[m])))
        if Bm[m, s] == 0.0:
            continue
        key = (s, float(np.round(tau[m], 15)))
        groups.setdefault(key, []).append(m)
    keys = sorted(groups, key=lambda kv: (kv[0], kv[1]))
    k = len(keys)
    Az = np.zeros((k, k))
    Bz = np.zeros((k, 2))
    Cz = np.zeros((2, k))
    for i, key in enumerate(keys):
        s, t = key
        Az[i, i] = -1.0 / t
        Bz[i, s] = 1.0 / t
        for m in groups[key]:
            r = Bm[m, s] * t                    # residue r_m (K/W) - Bm = r / tau
            Cz[:, i] += C[:, m] * r
    return Az, Bz, Cz, np.diag(Az)


# close ring n's thermal block with local heater and optical slopes, then discretize.
# dP_heater = k_u*du + k_T*dT_heater
# dP_abs = aR*(dT_ring+d) + aH*dT_heater
# dP_drop = mR*(dT_ring+d) + mH*dT_heater
# k_u uses W/code.
# k_T uses W/K and is negative for voltage drive.
# aR/aH/mR/mH use W/K.
# s=d(lambda_res)/dT_ring uses m/K.
# gy is monitor codes per W.
# d is an additive ring-temperature
# change in K, entering every ring-temperature optical path.
# a rigid wavelength shift differs slightly because coupler dispersion makes ring-temperature and line-wavelength slopes differ by about 0.4%.
# StaticPoint retains rigid-shift slopes for reporting, but they do not drive this disturbance input.
# with cR/cH reading ring/heater temperature and bh/bw applying heater/absorbed power, a = A_th + bh*k_T*cH + bw*(aR*cR+aH*cH)
# B = [bh*k_u, bw*aR]
# C = [gy*(mR*cR+mH*cH), s*cR]
# D = [[0, gy*mR], [0, s]]
# outer products implement the row/column products in A.
# the own-ring block omits 1.5–3% inter-ring thermal coupling with ms poles.
# on the negative-feedback flank aR<0, heater-to-detuning DC gain is divided by 1-Z_opt(0)*aR = 1+G*|P'|, where G=s*Z_opt and P'=dP_abs/dlambda_res.
# settle_tau_s>0 adds a heater DAC code-filter state.
# discretize A/B exactly with a matrix exponential for held inputs over Ts.
# leave C/D unchanged.
# tau_u and tau_m are delay parts in plant ticks.
# dt is the plant tick in s.
# combine delay on the heater-input path - delayed augments the state.
def _model_for_ring(
    sp: StaticPoint,
    pp,
    b: int,
    n: int,
    Ts: float,
    tau_u: float,
    tau_m: float,
    dt: float,
    settle_tau_s: float = 0.0,
) -> LinearModel:
    A_th, B_th, C_th, poles = _ring_thermal_block(pp, b, n)
    ring_temp_readout, heater_temp_readout = C_th[0], C_th[1]
    heater_power_input_vector, absorbed_power_input_vector = B_th[:, 0], B_th[:, 1]
    d_heater_power_d_code, d_heater_power_d_heater_temp = sp.dp_dcode[n], sp.dp_dth_heater[n]
    d_absorbed_power_d_ring_temp, d_absorbed_power_d_heater_temp, d_absorbed_power_d_detuning = (
        sp.dpabs_dtr[n],
        sp.dpabs_dth[n],
        sp.dpabs_dd[n],
    )
    d_drop_power_d_ring_temp, d_drop_power_d_heater_temp, d_drop_power_d_detuning = (
        sp.dpdrop_dtr[n],
        sp.dpdrop_dth[n],
        sp.dpdrop_dd[n],
    )
    monitor_codes_per_w, d_detuning_d_ring_temp = sp.codes_per_w[n], sp.s_m_per_k[n]
    A = (
        A_th
        + np.outer(heater_power_input_vector, d_heater_power_d_heater_temp * heater_temp_readout)
        + np.outer(
            absorbed_power_input_vector,
            d_absorbed_power_d_ring_temp * ring_temp_readout
            + d_absorbed_power_d_heater_temp * heater_temp_readout,
        )
    )
    Bc = np.stack(
        [
            heater_power_input_vector * d_heater_power_d_code,
            absorbed_power_input_vector * d_absorbed_power_d_ring_temp,
        ],
        axis=1,
    )
    Cc = np.stack(
        [
            monitor_codes_per_w
            * (
                d_drop_power_d_ring_temp * ring_temp_readout
                + d_drop_power_d_heater_temp * heater_temp_readout
            ),
            d_detuning_d_ring_temp * ring_temp_readout,
        ],
        axis=0,
    )
    Dc = np.array([[0.0, monitor_codes_per_w * d_drop_power_d_ring_temp], [0.0, d_detuning_d_ring_temp]])
    names = tuple(
        f"{'hw'[int(np.argmax(np.abs(B_th[i])))]}_tau{(-1.0 / p) * 1e6:.3g}us" for i, p in enumerate(poles)
    )
    if settle_tau_s > 0:  # first-order settle filter of the heater DAC on the code
        m = A.shape[0]
        A2 = np.zeros((m + 1, m + 1))
        A2[:m, :m] = A
        A2[:m, m] = Bc[:, 0]
        A2[m, m] = -1.0 / settle_tau_s
        B2 = np.zeros((m + 1, 2))
        B2[m, 0] = 1.0 / settle_tau_s
        B2[:m, 1] = Bc[:, 1]
        Cc = np.concatenate([Cc, np.zeros((2, 1))], axis=1)
        A, Bc = A2, B2
        names = names + ("settle",)
    Ad, Bd = discretize_zoh(A, Bc, Ts)
    total_delay_ticks = tau_u + tau_m
    return LinearModel(
        A=Ad,
        B=Bd,
        C=Cc.copy(),
        D=Dc.copy(),
        delay_ticks=int(round(total_delay_ticks)),
        Ac=A,
        Bc=Bc,
        Cc=Cc,
        Dc=Dc,
        Ts=float(Ts),
        dt_s=float(dt),
        delay_exact_ticks=float(total_delay_ticks),
        tau_u_ticks=float(tau_u),
        tau_m_ticks=float(tau_m),
        ring=int(n),
        op=sp,
        x_names=names,
    )


# (N,) sample phase of every ring's monitor ADC in ticks (`ring.monitor.adc_mux` - round_robin staggers the rings that share a converter - the plant's own rule, `mrm.plant.sensing.MonitorHw.phase`).
def _adc_phases(pp) -> np.ndarray:
    from mrm.plant.sensing import MonitorHw
    return np.asarray(MonitorHw.assembly_monitor_from_plant(pp).phase, np.int64).reshape(-1)


# return (Ts, tau_u, tau_m, dt) for world b, all in s.
# Ts is the controller period, and dt is the plant tick.
# tau_u includes controller latency, heater DAC latency, and whole-tick thermal transport delay.
# tau_m is mean measurement age at the controller edge.
# use the ring's adc_phase_ticks and controller phase zero from ControllerSpec.from_config.
def _loop_timing(pp, cfg, Ts, latency_ticks, measurement, transport_delay: bool = True, b: int = 0,
                 adc_phase_ticks: int = 0):
    from mrm.plant.sensing import AFE_INTEGRATE_DUMP
    timing = pp.timing
    dt = float(timing.dt_s)

    def wb(x):
        a = np.asarray(x, float).reshape(-1)
        return float(a[b if a.size > 1 else 0])
    if Ts is None:
        rate = _cfg_si(cfg, "controller_interface.update_rate_hz", None)
        Ts = (1.0 / rate) if rate else int(timing.controller_period_ticks) * dt
    period = int(round(Ts / dt))
    if abs(period * dt - Ts) > 1e-9 * Ts:
        raise ValueError(f"Ts = {Ts} s is not a whole number of plant ticks ({dt} s)")
    dac_delay_ticks = wb(timing.heater_latency_ticks)
    if transport_delay:
        transport_delay_s = getattr(pp.thermal.system, "transport_delay_s", None)
        if transport_delay_s is not None:
            dac_delay_ticks += float(np.rint(wb(transport_delay_s) / dt))
    tau_u = float(latency_ticks) + dac_delay_ticks
    monitor = pp.monitor
    afe_id = int(np.asarray(monitor.afe_type).reshape(-1)[0])
    window_ticks = int(wb(timing.integration_window_ticks)) if afe_id == AFE_INTEGRATE_DUMP else 1
    afe_delay_ticks = 0.0 if afe_id == AFE_INTEGRATE_DUMP else wb(monitor.afe_tau_s) / dt
    adc_latency_ticks = int(wb(timing.monitor_latency_ticks))
    if measurement == "none":            # full state at the edge (the Truth-fed oracle) - actuation delay only
        tau_m = 0.0
    else:
        tau_m = measurement_age_ticks(period, int(timing.adc_period_ticks), adc_latency_ticks, window_ticks,
            mode=measurement,
                                      afe_tau_ticks=afe_delay_ticks, adc_phase_ticks=int(adc_phase_ticks))
    return float(period * dt), tau_u, tau_m, dt


_BANK_CACHE: dict[tuple, list] = {}   # (fingerprint, op point, Ts, latency, measurement) -> models (cleared above 32)


# `linearize` for every ring of the bank (one static solve).
# returns N LinearModels.
# `pp` (default - `nominal_plant_params` of `nominal_cfg`), `b` and `cond` (default - `conditions_from_config`) exist for verification against a known world and for the Truth-fed oracle - a controller never passes them.
# results for the nominal design are cached (config fingerprint, operating point, Ts, latency, measurement).
def linearize_bank(nominal_cfg, operating_point: OperatingPoint | None = None, Ts: float | None = None, *,
                   latency_ticks: int = 0, measurement: str = "mean", knowledge: Iterable[str] | None = None,
                   pp=None, b: int = 0, cond: Conditions | None = None) -> list[LinearModel]:
    if knowledge is not None:
        check_knowledge(knowledge, who="linearize")
    nominal_cfg = _model_config(nominal_cfg)
    point = OperatingPoint() if operating_point is None else operating_point
    key = None
    if pp is None and cond is None:
        fp = helper_design_fingerprint(nominal_cfg)
        if fp is not None:
            det = point.detuning_m if point.detuning_m is None or np.ndim(point.detuning_m) == 0 else tuple(
                np.asarray(point.detuning_m, float).ravel())
            key = (fp, replace(point, ring=0, detuning_m=None), det, Ts, int(latency_ticks), measurement)
            if key in _BANK_CACHE:
                return list(_BANK_CACHE[key])
    if pp is None:
        pp = nominal_plant_params(nominal_cfg)
    models = _linearize_bank(nominal_cfg, point, Ts, latency_ticks, measurement, pp, b, cond)
    if key is not None:
        if len(_BANK_CACHE) > 32:
            _BANK_CACHE.clear()
        _BANK_CACHE[key] = list(models)
    return models


# the work of `linearize_bank` - the detuning target, one static point, then one model per ring.
def _linearize_bank(nominal_cfg, point, Ts, latency_ticks, measurement, pp, b, cond=None):
    cond = conditions_from_config(pp, b, cfg=nominal_cfg, op=point) if cond is None else cond
    N = int(pp.n_rings)
    if point.detuning_m is not None:
        target = np.broadcast_to(np.asarray(point.detuning_m, float), (N,))
    elif point.detuning_frac_of_peak is not None:
        target = _detuning_for_fraction(pp, b, cond, float(point.detuning_frac_of_peak))
    else:
        target = oma_optimal_detuning(pp, b, cond=cond)[0]
    static_state = static_point(pp, b, target, cond=cond, pga_select=point.pga_select)
    settle_times_s = np.asarray(pp.heater.settle_tau_s, float).reshape(-1)
    settle_time_s = float(settle_times_s[b if settle_times_s.size > 1 else 0])
    phases = _adc_phases(pp) if measurement != "none" else np.zeros(N, np.int64)
    out = []
    for n in range(N):        # tau_m per ring - an ADC mux samples the rings that share a converter at staggered phases
        Ts_, tau_u, tau_m, dt = _loop_timing(pp, nominal_cfg, Ts, latency_ticks, measurement, b=b,
                                             adc_phase_ticks=int(phases[n]))
        out.append(_model_for_ring(static_state, pp, b, n, Ts_, tau_u, tau_m, dt, settle_time_s))
    return out


# Stable-side detuning (> 0) where the drop power is frac of its peak (bisection per ring).
def _detuning_for_fraction(pp, b, cond, frac):
    if not 0.0 < frac < 1.0:
        raise ValueError("detuning_frac_of_peak must be in (0, 1)")
    N = int(pp.n_rings)

    def drop(x):
        t = _ring_temperature_for(pp, b, x, cond)
        return bank_optics(pp, b, t, _heater_t_for(pp, b, t, cond), cond)[0].drop_sum
    peak_drop_w = drop(np.zeros(N))
    lo = np.zeros(N)
    hi = np.full(N, 2e-9)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        above = drop(mid) > frac * peak_drop_w
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    return 0.5 * (lo + hi)


# return one nominal ring's small-signal LinearModel.
# nominal_cfg is ControllerSpec.nominal or Config.
# realize it with nominal uncertainty and no variation.
# operating_point defaults to ring zero at stable OMA optimum, with scenario ambient and bias.
# Ts is the controller period in s, default inverse update rate.
# require a whole number of plant ticks.
# latency_ticks adds the controller's digital pipeline to input delay.
# measurement selects block 'mean', 'latest', or 'none' for a full-state oracle with no measurement delay.
# knowledge, when supplied, is checked first.
# unpack the result as A, B, C, D, delay_ticks if useful.
def linearize(nominal_cfg, operating_point: OperatingPoint | None = None, Ts: float | None = None, *,
              latency_ticks: int = 0, measurement: str = "mean", knowledge: Iterable[str] | None = None
              ) -> LinearModel:
    point = OperatingPoint() if operating_point is None else operating_point
    models = linearize_bank(nominal_cfg, point, Ts, latency_ticks=latency_ticks, measurement=measurement,
                            knowledge=knowledge)
    if not 0 <= point.ring < len(models):
        raise ValueError(f"operating_point.ring = {point.ring} outside 0..{len(models) - 1}")
    return models[point.ring]
