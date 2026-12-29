# build small-signal ring-control models around a nominal operating point.
# a LinearModel with matrices A, B, C, D and loop delay.
# inputs are heater DAC codes and an additive ring-temperature disturbance in K.
# outputs are monitor ADC codes and detuning in m.
# static_point first solves the bank at a target detuning.
# finite differences give local slopes.
# _assembly_ring_model combines those slopes with thermal states and heater dynamics.
# assembly_linear_bank_models builds one model per ring from one bank solve.
# units are SI unless labelled codes.
# delta=lambda_res-lambda_line, with lambda_res averaged over the NRZ levels.
# positive delta puts the resonance at longer wavelength than the fixed laser.
# on the self-locking flank, warming reduces optical absorption.
# this negative feedback reduces heater-to-detuning gain.
# StaticPoint.physics_selfheat_factor gives that reduction factor.
# the default target maximizes nominal OMA among points passing the optical stability criterion.
# it is not a fixed fraction of transmission.
# model_nominal knowledge permits the unsampled model, realized with uncertainty='nominal' and variation='off'.
# NominalView removes experiment seeds and scenario disturbances before realization.
# lightmatter_2026_eight_ring_transmitter's default line_grid/ring_to_line tokens do not grant this model.
# experiments must add the token.
# plain Config and explicit PlantParams are also accepted for verification and the Truth-fed oracle.
# a registered controller must not pass sampled parameters through those verification entry points.
# combine command latency and mean measurement age on the heater-input path.
# LinearModel.assembly_delayed_model includes fractional delay with past inputs as extra states.
# helper_measurement_age_ticks accounts for ADC integration, converter latency, controller/ADC phase, and mux staggering.
# see _assembly_ring_model for the feedback equations and assembly_delayed_zero_order_hold for the held-input delay model.
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np

from mrm.control.design_models.conditions import (
    Conditions,
    OperatingPoint,
    _solver_ring_temperature_for_detuning,
    physics_bank_optics,
    assembly_conditions_from_config,
    physics_resonance_detuning_m,
)
from mrm.control.design_models.equilibrium import (
    StaticPoint,
    solver_static_point,
)
from mrm.params.realization.properties import PlantParams
from mrm.core.device_inputs import helper_design_fingerprint
from mrm.control.design_models.knowledge import (
    KNOWLEDGE_TOKEN,
    _helper_config_si_value,
    _helper_model_config,
    validation_knowledge_tokens,
    assembly_nominal_plant_params,
)
from mrm.control.design_models.optical_target import (
    _solver_heater_temperatures,
    physics_oma_curve,
    solver_oma_optimal_detuning,
)
from mrm.control.design_models.response import (
    LinearModel,
    assembly_delayed_zero_order_hold,
    assembly_zero_order_hold,
    helper_measurement_age_ticks,
)
from mrm.control.knowledge import KnowledgeError

__all__ = [
    'Conditions',
    'KNOWLEDGE_TOKEN',
    'KnowledgeError',
    'LinearModel',
    'OperatingPoint',
    'StaticPoint',
    '_helper_config_si_value',
    '_solver_heater_temperatures',
    '_helper_model_config',
    '_solver_ring_temperature_for_detuning',
    'physics_bank_optics',
    'validation_knowledge_tokens',
    'assembly_conditions_from_config',
    'assembly_delayed_zero_order_hold',
    'assembly_zero_order_hold',
    'assembly_linear_model',
    'assembly_linear_bank_models',
    'helper_measurement_age_ticks',
    'assembly_nominal_plant_params',
    'physics_oma_curve',
    'solver_oma_optimal_detuning',
    'physics_resonance_detuning_m',
    'helper_ring_block_lags',
    'solver_static_point',
]


# map the grouped states of ring n's own thermal block (`_assembly_ring_thermal_block` order) to the plant's lags.
# return lag_index (k,), residue (k,) in K/W, and source (k,).
# source 0 means heater, and source 1 means waveguide.
# for rest or steady initialization, grouped state i equals x[lag_index[i]]/residue[i].
# lags with the same source and tau evolve in proportion to their residues.
# the ring observer's lag is chosen when it exists.
def helper_ring_block_lags(
    pp: PlantParams,  # pp = device (mixed units) - realized parameters with the assembled thermal system - type PlantParams
    b: int,  # b = world (1) - zero-based realization index - type int scalar
    n: int,  # n = ring (1) - zero-based ring index - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = lag_index (1) - plant lag representing each grouped state, length k groups - type int64 ndarray
    np.ndarray,  # return[1] = residue (K/W) - residue of that lag, length k groups - type float ndarray
    np.ndarray,  # return[2] = source (1) - 0 for heater and 1 for waveguide, length k groups - type int64 ndarray
]:
    sysm = pp.thermal.system
    # a single-world thermal system serves every world.
    bb = b if sysm.helper_world_count > 1 else 0
    obs = [int(sysm.ring_obs[n]), int(sysm.heater_obs[n])]
    src = [int(sysm.heater_src[n]), int(sysm.wg_src[n])]
    groups: dict[tuple[int, float], list[int]] = {}
    # group the plant lags that connect ring n's own sources to its own observers.
    for m in range(sysm.helper_lag_count):
        # a lag outside ring n's observers or sources belongs to another block.
        if int(sysm.lag_obs[m]) not in obs or int(sysm.lag_src[m]) not in src:
            continue
        r = float(sysm.res_k_per_w[bb, m])
        # a lag with zero residue contributes nothing to the observers.
        if r == 0.0:
            continue
        # lags with the same source and tau evolve in proportion to their residues.
        s = src.index(int(sysm.lag_src[m]))
        groups.setdefault((s, float(np.round(sysm.taus_s[bb, m], 15))), []).append(m)
    # sorted (source, tau) keys give the `_assembly_ring_thermal_block` state order.
    keys = sorted(groups)
    idx, res, srcs = [], [], []
    # one representative lag per grouped state.
    for key in keys:
        ms = groups[key]
        # the ring observer's lag is chosen when it exists.
        ring_first = [m for m in ms if int(sysm.lag_obs[m]) == obs[0]] or ms
        m = ring_first[0]
        idx.append(m)
        res.append(float(sysm.res_k_per_w[bb, m]))
        srcs.append(key[0])
    return (
        np.array(idx, np.int64),
        np.array(res),
        np.array(srcs, np.int64),
    )


# form a minimal ring/heater thermal block with heater and waveguide sources.
# lags with the same source and tau share one state z.
# that state satisfies dz/dt=(u_src-z)/tau exactly.
# each observer reads sum(r*z).
# returns (A, B (k, 2), C (2, k), poles).
def _assembly_ring_thermal_block(
    pp: PlantParams,  # pp = device (mixed units) - realized parameters with the assembled thermal system - type PlantParams
    b: int,  # b = world (1) - zero-based realization index - type int scalar
    n: int,  # n = ring (1) - zero-based ring index - type int scalar
) -> tuple[
    np.ndarray,  # return[0] = A (1/s) - diagonal state matrix with -1/tau per grouped state, shape (k, k) for k grouped states - type float ndarray
    np.ndarray,  # return[1] = B (1/s) - heater and waveguide source inputs, shape (k, 2) for k grouped states - type float ndarray
    np.ndarray,  # return[2] = C (K/W) - ring and heater temperature readouts, shape (2, k) for k grouped states - type float ndarray
    np.ndarray,  # return[3] = poles (1/s) - diagonal of A, length k grouped states - type float ndarray
]:
    from mrm.plant.thermal import physics_thermal_state_space
    sysm = pp.thermal.system
    obs = [int(sysm.ring_obs[n]), int(sysm.heater_obs[n])]
    src = [int(sysm.heater_src[n]), int(sysm.wg_src[n])]
    # a single-world thermal system serves every world.
    A, Bm, C, _ = physics_thermal_state_space(sysm, b if sysm.helper_world_count > 1 else 0, obs=obs, src=src)
    # each lag obeys dz/dt = -z/tau + input, so tau = -1/A_mm.
    tau = -1.0 / np.diag(A)
    groups: dict[tuple[int, float], list[int]] = {}
    # lags with the same source and tau share one state z.
    for m in range(A.shape[0]):
        # the largest input column identifies the source that drives this lag.
        s = int(np.argmax(np.abs(Bm[m])))
        # a lag driven by neither source is left out.
        if Bm[m, s] == 0.0:
            continue
        key = (s, float(np.round(tau[m], 15)))
        groups.setdefault(key, []).append(m)
    # k is the number of grouped (source, tau) states, in sorted key order.
    keys = sorted(groups)
    k = len(keys)
    Az = np.zeros((k, k))
    Bz = np.zeros((k, 2))
    Cz = np.zeros((2, k))
    # that state satisfies dz/dt=(u_src-z)/tau exactly.
    for i, key in enumerate(keys):
        s, t = key
        # dz/dt = -z/tau + u_src/tau.
        Az[i, i] = -1.0 / t
        Bz[i, s] = 1.0 / t
        # each observer reads sum(r*z) over the lags in the group.
        for m in groups[key]:
            r = Bm[m, s] * t                    # residue r_m (K/W) - Bm = r / tau
            Cz[:, i] += C[:, m] * r
    return (
        Az,
        Bz,
        Cz,
        np.diag(Az),
    )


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
def _assembly_ring_model(
    sp: StaticPoint,  # sp = static point (mixed units) - bank operating point with local heater and optical slopes - type StaticPoint
    pp: PlantParams,  # pp = device (mixed units) - realized parameters with the assembled thermal system - type PlantParams
    b: int,  # b = world (1) - zero-based realization index - type int scalar
    n: int,  # n = ring (1) - zero-based ring index - type int scalar
    Ts: float,  # Ts = period (s) - held-input discretization interval - type float scalar
    tau_u: float,  # tau_u = command delay (plant ticks) - delay on the heater-input path - type float scalar
    tau_m: float,  # tau_m = measurement age (plant ticks) - mean age of the monitor sample - type float scalar
    dt: float,  # dt = tick (s) - duration of one plant tick - type float scalar
    settle_tau_s: float = 0.0,  # settle_tau_s = settle time constant (s) - heater DAC code filter, or zero for none - type float scalar
) -> LinearModel:  # return = model (mixed units) - discrete and continuous small-signal model of ring n with its loop delay - type LinearModel
    A_th, B_th, C_th, poles = _assembly_ring_thermal_block(pp, b, n)
    ring_temp_readout, heater_temp_readout = C_th[0], C_th[1]
    heater_power_input_vector, absorbed_power_input_vector = B_th[:, 0], B_th[:, 1]
    # local slopes of ring n at the static point - k_u, k_T, aR, aH, mR, mH, gy and s.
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
    # a = A_th + bh*k_T*cH + bw*(aR*cR+aH*cH), with outer products for the row/column products.
    A = (
        A_th
        + np.outer(heater_power_input_vector, d_heater_power_d_heater_temp * heater_temp_readout)
        + np.outer(
            absorbed_power_input_vector,
            d_absorbed_power_d_ring_temp * ring_temp_readout
            + d_absorbed_power_d_heater_temp * heater_temp_readout,
        )
    )
    # B = [bh*k_u, bw*aR]
    Bc = np.stack(
        [
            heater_power_input_vector * d_heater_power_d_code,
            absorbed_power_input_vector * d_absorbed_power_d_ring_temp,
        ],
        axis=1,
    )
    # C = [gy*(mR*cR+mH*cH), s*cR]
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
    # D = [[0, gy*mR], [0, s]]
    Dc = np.array([[0.0, monitor_codes_per_w * d_drop_power_d_ring_temp], [0.0, d_detuning_d_ring_temp]])
    # name each thermal state by its source and time constant in microseconds.
    names = tuple(
        f"{'hw'[int(np.argmax(np.abs(B_th[i])))]}_tau{(-1.0 / p) * 1e6:.3g}us" for i, p in enumerate(poles)
    )
    if settle_tau_s > 0:  # first-order settle filter of the heater DAC on the code
        # the filtered code c_f is a new state that drives the heater column in place of the code.
        m = A.shape[0]
        A2 = np.zeros((m + 1, m + 1))
        A2[:m, :m] = A
        A2[:m, m] = Bc[:, 0]
        # dc_f/dt = (u - c_f) / settle_tau_s.
        A2[m, m] = -1.0 / settle_tau_s
        B2 = np.zeros((m + 1, 2))
        B2[m, 0] = 1.0 / settle_tau_s
        # the disturbance input and the outputs do not pass through the filter.
        B2[:m, 1] = Bc[:, 1]
        Cc = np.concatenate([Cc, np.zeros((2, 1))], axis=1)
        A, Bc = A2, B2
        names = names + ("settle",)
    # discretize A/B exactly with a matrix exponential for held inputs over Ts.
    Ad, Bd = assembly_zero_order_hold(A, Bc, Ts)
    # combine delay on the heater-input path.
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
def _helper_adc_phases(
    pp: PlantParams,  # pp = device (mixed units) - realized parameters with monitor and timing settings - type PlantParams
) -> np.ndarray:  # return = phases (plant ticks) - monitor ADC sample phase of each ring, length ring count - type int64 ndarray
    from mrm.plant.sensing import MonitorHw
    return np.asarray(MonitorHw.assembly_monitor_from_plant(pp).phase, np.int64).reshape(-1)


# select a shared or world-specific hardware timing value without changing its units.
def _helper_world_timing_value(
    world: int,  # world = b (1) - zero-based realization index - type int scalar
    values: object,  # values = timing (field units) - shared scalar or flattened series of per-world settings - type array-like of length one or batch size
) -> float:  # return = timing (field units) - selected delay or window in its supplied units - type float scalar
    timing = np.asarray(values, float).reshape(-1)
    # a single hardware setting applies to every simulated world.
    return float(timing[world if timing.size > 1 else 0])


# assemble the controller sample period and the actuation and sensing delays for one ring.
def _assembly_loop_timing(
    pp: PlantParams,  # pp = device (mixed units) - realized sensing, actuation and thermal timing - type PlantParams
    cfg: object,  # cfg = design (mixed units) - nominal configuration supplying the controller update rate - type configuration object
    Ts: float | None,  # Ts = period (s) - requested controller update interval or None for the configured period - type float or None
    latency_ticks: int,  # latency_ticks = pipeline (plant ticks) - controller computation delay before a command is issued - type int scalar
    measurement: str,  # measurement = mode (1) - mean or latest ADC sample, or none for direct state observation - type str
    transport_delay: bool = True,  # transport_delay = include transport (1) - include thermal transport on the command path - type bool
    b: int = 0,  # b = world (1) - realization whose hardware delays apply - type int scalar
    adc_phase_ticks: int = 0,  # adc_phase_ticks = sample phase (plant ticks) - ring sampling offset relative to tick zero - type int scalar
) -> tuple[
    float,  # return[0] = period (s) - controller interval aligned to whole plant ticks - type float scalar
    float,  # return[1] = command delay (plant ticks) - computation, DAC and selected thermal transport delays - type float scalar
    float,  # return[2] = measurement age (plant ticks) - average age of the observed signal at the controller edge - type float scalar
    float,  # return[3] = dt (s) - duration of one plant tick - type float scalar
]:
    from mrm.plant.sensing import AFE_INTEGRATE_DUMP
    timing = pp.timing
    dt = float(timing.dt_s)

    # use the device schedule when the caller supplies no controller period.
    if Ts is None:
        rate = _helper_config_si_value(cfg, "controller_interface.update_rate_hz", None)
        # the reciprocal update rate gives seconds per update, with tick timing as the fallback.
        Ts = (1.0 / rate) if rate else int(timing.controller_period_ticks) * dt
    # controller edges can only occur on integer multiples of the plant tick.
    period = int(round(Ts / dt))
    # tolerate roundoff when converting an exact tick multiple between seconds and ticks.
    if abs(period * dt - Ts) > 1e-9 * Ts:
        raise ValueError(f"Ts = {Ts} s is not a whole number of plant ticks ({dt} s)")
    dac_delay_ticks = _helper_world_timing_value(b, timing.heater_latency_ticks)
    # include the travel time from heater to thermal response when requested.
    if transport_delay:
        transport_delay_s = getattr(pp.thermal.system, "transport_delay_s", None)
        # devices with an explicit transport delay apply it in whole plant ticks.
        if transport_delay_s is not None:
            # divide seconds by the tick duration before rounding to a hardware event time.
            dac_delay_ticks += float(np.rint(_helper_world_timing_value(b, transport_delay_s) / dt))
    # command propagation starts after the controller pipeline issues the code.
    tau_u = float(latency_ticks) + dac_delay_ticks
    monitor = pp.monitor
    afe_id = int(np.asarray(monitor.afe_type).reshape(-1)[0])
    # an integrating converter reports a window average, whereas the RC front end samples once.
    window_ticks = int(_helper_world_timing_value(b, timing.integration_window_ticks)) if afe_id == AFE_INTEGRATE_DUMP else 1
    # the RC time constant contributes signal age in addition to converter latency.
    afe_delay_ticks = 0.0 if afe_id == AFE_INTEGRATE_DUMP else _helper_world_timing_value(b, monitor.afe_tau_s) / dt
    adc_latency_ticks = int(_helper_world_timing_value(b, timing.monitor_latency_ticks))
    # direct observation uses the state at the controller edge and has zero sample age.
    if measurement == "none":
        tau_m = 0.0
    else:
        # the converter phase and sample selection determine the age at each update edge.
        tau_m = helper_measurement_age_ticks(period, int(timing.adc_period_ticks), adc_latency_ticks, window_ticks,
            mode=measurement,
                                      afe_tau_ticks=afe_delay_ticks, adc_phase_ticks=int(adc_phase_ticks))
    # convert the scheduling period back to seconds while preserving the two delays in ticks.
    return (
        float(period * dt),
        tau_u,
        tau_m,
        dt,
    )


_BANK_CACHE: dict[tuple, list] = {}   # (fingerprint, op point, Ts, latency, measurement) -> models (cleared above 32)


# `linearize` for every ring of the bank (one static solve).
# returns N LinearModels.
# `pp` (default - `assembly_nominal_plant_params` of `nominal_cfg`), `b` and `cond` (default - `assembly_conditions_from_config`) exist for verification against a known world and for the Truth-fed oracle - a controller never passes them.
# results for the nominal design are cached (config fingerprint, operating point, Ts, latency, measurement).
def assembly_linear_bank_models(
    nominal_cfg: object,  # nominal_cfg = design (mixed units) - ControllerSpec.nominal view or Config of the nominal design - type object
    operating_point: OperatingPoint | None = None,  # operating_point = operating point (mixed units) - target and conditions, or None for the defaults - type OperatingPoint or None
    Ts: float | None = None,  # Ts = period (s) - controller update interval, or None for the inverse update rate - type float or None
    *,
    latency_ticks: int = 0,  # latency_ticks = pipeline (plant ticks) - controller digital pipeline added to input delay - type int
    measurement: str = "mean",  # measurement = mode (1) - mean or latest ADC sample, or none for direct state observation - type str
    knowledge: Iterable[str] | None = None,  # knowledge = granted tokens (1) - controller knowledge checked first, or None to skip the check - type Iterable[str] or None
    pp: PlantParams | None = None,  # pp = device (mixed units) - realized parameters for verification, or None for the nominal design - type PlantParams or None
    b: int = 0,  # b = world (1) - zero-based realization index - type int
    cond: Conditions | None = None,  # cond = conditions (mixed units) - applied conditions for verification, or None for the configured ones - type Conditions or None
) -> list[LinearModel]:  # return = models (mixed units) - one small-signal model per ring, length ring count - type list[LinearModel]
    # knowledge, when supplied, is checked first.
    if knowledge is not None:
        validation_knowledge_tokens(knowledge, who="linearize")
    nominal_cfg = _helper_model_config(nominal_cfg)
    # a missing operating point uses the OperatingPoint defaults.
    point = OperatingPoint() if operating_point is None else operating_point
    key = None
    # results for the nominal design are cached, while explicit parameters or conditions bypass the cache.
    if pp is None and cond is None:
        fp = helper_design_fingerprint(nominal_cfg)
        # only a provider that can compute an identity may supply a key for cached model results.
        if fp is not None:
            # an array detuning becomes a hashable tuple, while a scalar or None is kept.
            det = point.detuning_m if point.detuning_m is None or np.ndim(point.detuning_m) == 0 else tuple(
                np.asarray(point.detuning_m, float).ravel())
            # the bank covers every ring, so the key ignores the selected ring and stores the detuning as det.
            key = (fp, replace(point, ring=0, detuning_m=None), det, Ts, int(latency_ticks), measurement)
            # a cached bank is returned as a new list.
            if key in _BANK_CACHE:
                return list(_BANK_CACHE[key])
    # without explicit parameters, realize the nominal design.
    if pp is None:
        pp = assembly_nominal_plant_params(nominal_cfg)
    models = _assembly_linear_bank_models_uncached(nominal_cfg, point, Ts, latency_ticks, measurement, pp, b, cond)
    # only a cacheable request stores its result.
    if key is not None:
        # the cache is cleared above 32 entries rather than growing with every request.
        if len(_BANK_CACHE) > 32:
            _BANK_CACHE.clear()
        _BANK_CACHE[key] = list(models)
    return models


# the work of `assembly_linear_bank_models` - the detuning target, one static point, then one model per ring.
def _assembly_linear_bank_models_uncached(
    nominal_cfg: object,  # nominal_cfg = design (mixed units) - filtered nominal model configuration - type object
    point: OperatingPoint,  # point = operating point (mixed units) - detuning target and conditions - type OperatingPoint
    Ts: float | None,  # Ts = period (s) - controller update interval, or None for the inverse update rate - type float or None
    latency_ticks: int,  # latency_ticks = pipeline (plant ticks) - controller digital pipeline added to input delay - type int
    measurement: str,  # measurement = mode (1) - mean or latest ADC sample, or none for direct state observation - type str
    pp: PlantParams,  # pp = device (mixed units) - realized parameters of the bank - type PlantParams
    b: int,  # b = world (1) - zero-based realization index - type int
    cond: Conditions | None = None,  # cond = conditions (mixed units) - applied conditions, or None for those of the configuration - type Conditions or None
) -> list[LinearModel]:  # return = models (mixed units) - one small-signal model per ring, length ring count - type list[LinearModel]
    # conditions default to those of the configuration at the operating point.
    cond = assembly_conditions_from_config(pp, b, cfg=nominal_cfg, op=point) if cond is None else cond
    N = int(pp.n_rings)
    # an explicit detuning target applies to every ring.
    if point.detuning_m is not None:
        target = np.broadcast_to(np.asarray(point.detuning_m, float), (N,))
    elif point.detuning_frac_of_peak is not None:
        # a fraction of peak drop selects the stable-side detuning of each ring.
        target = _solver_detuning_for_fraction(pp, b, cond, float(point.detuning_frac_of_peak))
    else:
        # the default target maximizes nominal OMA among points passing the optical stability criterion.
        target = solver_oma_optimal_detuning(pp, b, cond=cond)[0]
    static_state = solver_static_point(pp, b, target, cond=cond, pga_select=point.pga_select)
    settle_times_s = np.asarray(pp.heater.settle_tau_s, float).reshape(-1)
    # a single heater setting applies to every simulated world.
    settle_time_s = float(settle_times_s[b if settle_times_s.size > 1 else 0])
    # direct state observation has no ADC sample phase.
    phases = _helper_adc_phases(pp) if measurement != "none" else np.zeros(N, np.int64)
    out = []
    for n in range(N):        # tau_m per ring - an ADC mux samples the rings that share a converter at staggered phases
        Ts_, tau_u, tau_m, dt = _assembly_loop_timing(pp, nominal_cfg, Ts, latency_ticks, measurement, b=b,
                                             adc_phase_ticks=int(phases[n]))
        out.append(_assembly_ring_model(static_state, pp, b, n, Ts_, tau_u, tau_m, dt, settle_time_s))
    return out


# evaluate the total dropped optical power when each ring sits at its requested detuning.
def _physics_drop_at_detuning(
    pp: PlantParams,  # pp = plant (mixed units) - optical, thermal and layout parameters of the bank - type PlantParams
    b: int,  # b = world (1) - zero-based index into the realized parameter batch - type int scalar
    cond: Conditions,  # cond = conditions (mixed units) - applied optical and electrical operating conditions - type Conditions
    detuning_m: np.ndarray,  # detuning_m = delta (m) - resonance wavelength minus assigned laser wavelength per ring - type ndarray of length ring count
) -> np.ndarray:  # return = drop (W) - dropped optical power summed over lines for each ring - type ndarray of length ring count
    ring_temperature = _solver_ring_temperature_for_detuning(pp, b, detuning_m, cond)
    heater_temperature = _solver_heater_temperatures(pp, b, ring_temperature, cond)
    # evaluate the optical bank with the temperatures corresponding to the requested wavelengths.
    return physics_bank_optics(pp, b, ring_temperature, heater_temperature, cond)[0].drop_sum


# Stable-side detuning (> 0) where the drop power is frac of its peak (bisection per ring).
def _solver_detuning_for_fraction(
    pp: PlantParams,  # pp = plant (mixed units) - optical, thermal and layout parameters of the bank - type PlantParams
    b: int,  # b = world (1) - zero-based index into the realized parameter batch - type int scalar
    cond: Conditions,  # cond = conditions (mixed units) - applied optical and electrical operating conditions - type Conditions
    frac: float,  # frac = fraction (1) - requested drop power as a fraction of its zero-detuning value - type float scalar
) -> np.ndarray:  # return = detuning_m (m) - positive detuning of each ring at the requested fraction, length ring count - type float ndarray
    # the target drop must lie strictly between zero and the peak.
    if not 0.0 < frac < 1.0:
        raise ValueError("detuning_frac_of_peak must be in (0, 1)")
    N = int(pp.n_rings)

    # the drop at zero detuning is the peak reference.
    peak_drop_w = _physics_drop_at_detuning(pp, b, cond, np.zeros(N))
    # bisect each ring's detuning between zero and 2 nm on the stable side.
    lo = np.zeros(N)
    hi = np.full(N, 2e-9)
    # 50 halvings shrink the 2 nm bracket below 2e-24 m.
    for _ in range(50):
        # test the midpoint of each ring's current bracket.
        mid = 0.5 * (lo + hi)
        # a drop still above the target puts the crossing at larger detuning.
        above = _physics_drop_at_detuning(pp, b, cond, mid) > frac * peak_drop_w
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    # return the bracket midpoint.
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
def assembly_linear_model(
    nominal_cfg: object,  # nominal_cfg = design (mixed units) - ControllerSpec.nominal view or Config of the nominal design - type object
    operating_point: OperatingPoint | None = None,  # operating_point = operating point (mixed units) - ring, target and conditions, or None for the defaults - type OperatingPoint or None
    Ts: float | None = None,  # Ts = period (s) - controller update interval, or None for the inverse update rate - type float or None
    *,
    latency_ticks: int = 0,  # latency_ticks = pipeline (plant ticks) - controller digital pipeline added to input delay - type int
    measurement: str = "mean",  # measurement = mode (1) - mean or latest ADC sample, or none for a full-state oracle with no measurement delay - type str
    knowledge: Iterable[str] | None = None,  # knowledge = granted tokens (1) - controller knowledge checked first, or None to skip the check - type Iterable[str] or None
) -> LinearModel:  # return = model (mixed units) - small-signal model of the selected ring - type LinearModel
    # operating_point defaults to ring zero at stable OMA optimum, with scenario ambient and bias.
    point = OperatingPoint() if operating_point is None else operating_point
    models = assembly_linear_bank_models(nominal_cfg, point, Ts, latency_ticks=latency_ticks, measurement=measurement,
                            knowledge=knowledge)
    # the selected ring must exist in the bank.
    if not 0 <= point.ring < len(models):
        raise ValueError(f"operating_point.ring = {point.ring} outside 0..{len(models) - 1}")
    return models[point.ring]
