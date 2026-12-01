# calibrate controllers from permitted nominal values and measured sensor codes.
# ControllerSpec provides knowledge-filtered nominal design and hardware limits.
# NominalDesign leaves ungranted fields as None.
# acquisition can measure the peak, floor, and slope or use documented defaults.
# this module does not import the plant, realize sampled parameters, or read Truth.
# KNOWLEDGE_TOKENS and FIELD_TOKENS define the coarse and fine knowledge vocabularies used here.
# nominal_design collects permitted design values.
# heater_power_w estimates nominal heater power.
# helper_drive_from_code maps codes to w=(code/code_max)^q, with q=2 for voltage/current and q=1 for power.
# w is proportional to ideal cold-resistance power.
# sweeps use uniform steps in w.
# solver_label_lines_by_pattern labels resonances from one sweep spanning a full FSR.
# it fits the nominal line-grid pattern while searching uncertain FSR, cyclic starting line, curvature, and drive law.
# the g26 8-line, 400 GHz grid has a distinctive gap between lines 4 and 3 for FSR 1.6–2.0 THz.
# factory_cal drives a CalBench with sensor/actuator access.
# an all-lines sweep supplies resonance positions.
# binary line-enable sweeps cross-check labels.
# the table stores noisy measured positions, monitor levels, and die temperature.
# physics_predicted_drive adjusts a warm-start drive for another die temperature when nominal tuning is available.
# see FactoryProcedure for timing and supply grouping.
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from mrm.control.startup.design import (
    FIELD_TOKENS,
    KNOWLEDGE_TOKENS,
    NominalDesign,
    helper_drive_exponent,
    validation_has_knowledge,
    assembly_nominal_design,
)
from mrm.control.startup.line_labels import (
    helper_code_from_drive,
    helper_drop_first_resonance,
    helper_fsr_prior_hz,
    physics_heater_current_a,
    physics_heater_power_w,
    solver_label_bank_by_pattern,
    solver_label_lines_by_pattern,
    helper_law_exponents,
    physics_predicted_crossing_pattern,
    helper_drive_from_code,
    helper_with_first_resonance,
)

__all__ = [
    'CalBench',
    'FIELD_TOKENS',
    'FactoryCalTable',
    'FactoryProcedure',
    'KNOWLEDGE_TOKENS',
    'NominalDesign',
    'helper_code_from_drive',
    'helper_drive_exponent',
    'helper_drop_first_resonance',
    'assembly_factory_cal_table',
    'helper_fsr_prior_hz',
    'validation_has_knowledge',
    'physics_heater_current_a',
    'physics_heater_power_w',
    'solver_label_bank_by_pattern',
    'solver_label_lines_by_pattern',
    'helper_law_exponents',
    'assembly_nominal_design',
    'physics_predicted_crossing_pattern',
    'helper_drive_from_code',
    'helper_with_first_resonance',
]


# 4. factory calibration
# What `factory_cal` needs from a test station - the controller spec, and the sensor/actuator access of mrm.plant.plant.Plant (`advance(inputs, n_ticks)`, `sample_sensors() -> (sensors, new)` at the last controller edge).
# the station's scenario must contain the procedure's laser line schedule (`FactoryProcedure.assembly_station_scenario`).
@runtime_checkable
class CalBench(Protocol):
    spec: Any

    def physics_advance_with_commands(
        self: CalBench,
        inputs: Mapping[str, Any] | None = None,  # inputs = u (codes) - named actuator arrays with a leading world axis - type Mapping[str, Any] or None
        n_ticks: int = 1,  # n_ticks = n (ticks) - requested duration of the update - type int scalar
    ) -> None: ...

    def io_sample_sensors(
        self: CalBench,
    ) -> tuple[
        dict,
        dict,
    ]: ...


# configure a simulated factory heater sweep.
# ambient_c sets station temperature.
# settle_s waits after laser turn-on.
# cool_s turns heaters off between sweeps.
# fast thermal poles settle during cooling, while the ms tail remains measurement error.
# group_size=1 sweeps in bus order, preserving warm-start history for each all-lines sweep.
# None uses as many rings as nominal supply permits at w_max.
# upstream swept rings can dim downstream lines.
# w_max is maximum drive, default 0.85.
# nominal g26 needs about 0.62–0.70 for one FSR plus a crossing.
# dw is drive increment per controller period, default acquisition step.
# n_events defaults to L+1.
# line_coding adds ceil(log2(L)) binary line-enable sweeps after the all-lines sweeps to cross-check labels.
# table_noise_codes adds RMS code rounding/storage noise.
# seed controls those extra draws.
@dataclass(frozen=True)
class FactoryProcedure:
    ambient_c: float = 25.0
    settle_s: float = 300e-6
    group_size: int | None = 1
    w_max: float = 0.85
    dw: float | None = None
    n_events: int | None = None
    cool_s: float = 300e-6
    line_coding: bool = True
    table_noise_codes: float = 0.0
    seed: int = 0

    # Enabled-line masks (L,) of the sweeps of one group - all lines, then one per bit of the line index.
    def helper_line_sets(
        self: FactoryProcedure,  # self = procedure (mixed units) - heater sweep, sample timing and conditions for factory calibration - type FactoryProcedure
        n_lines: int,
    ) -> list[np.ndarray]:
        sets = [np.ones(n_lines, bool)]
        if self.line_coding and n_lines > 1:
            nb = int(math.ceil(math.log2(n_lines)))
            for k in range(nb):
                sets.append(((np.arange(n_lines) >> k) & 1).astype(bool))
        return sets

    # timing of the procedure in controller periods - groups, sweep length, schedule of line sets.
    def assembly_procedure_plan(
        self: FactoryProcedure,  # self = procedure (mixed units) - heater sweep, sample timing and conditions for factory calibration - type FactoryProcedure
        spec,
        design: NominalDesign | None = None,
    ) -> dict:
        design_values = assembly_nominal_design(spec) if design is None else design
        n_rings, n_lines = spec.n_rings, spec.n_lines
        dw = self.dw if self.dw is not None else ((design_values.physics_fwhm_w / 3.5) if design_values.physics_fwhm_w else 0.004)
        steps = int(math.ceil(self.w_max / dw)) + 3
        group_size = self.group_size
        if group_size is None:
            group_size = 1
            if design_values.supply_power_max_w is not None and design_values.heater_law is not None:
                code = helper_code_from_drive(self.w_max, design_values.code_max, design_values.drive_q or 2)
                single_power_w, single_current_a = float(physics_heater_power_w(code,
                    design_values)), float(physics_heater_current_a(code, design_values))
                group_size = int(max(1, min(n_rings,
                    math.floor(0.9 * min(design_values.supply_power_max_w / max(single_power_w, 1e-12),
                                                              design_values.supply_current_max_a / max(single_current_a, 1e-12))))))
        order = list(spec.bus_order)
        groups = [order[i::int(math.ceil(n_rings / group_size))] for i in range(int(math.ceil(n_rings / group_size)))]
        controller_ticks = spec.period_ticks
        settle = int(math.ceil(self.settle_s / spec.tick_s / controller_ticks))
        cool = int(math.ceil(self.cool_s / spec.tick_s / controller_ticks))
        sets = self.helper_line_sets(n_lines)
        schedule = []                          # (start period, end period, group index, line set index)
        t = settle
        # every group's all-lines sweep first (in bus order), then the line-coding sweeps - a ring's all-lines sweep must start from the state of the laser turn-on, which line toggling would change
        for line_set_index in range(len(sets)):
            for group_index in range(len(groups)):
                schedule.append((t, t + steps, group_index, line_set_index))
                t += steps + cool
        return {"dw": dw, "steps": steps, "groups": groups, "sets": sets, "schedule": schedule, "settle": settle,
                "cool": cool, "total_periods": t, "period_ticks": controller_ticks}

    # the station scenario - ambient, and the laser line enables of `plan` (mrm.scenarios).
    def assembly_station_scenario(
        self: FactoryProcedure,  # self = procedure (mixed units) - heater sweep, sample timing and conditions for factory calibration - type FactoryProcedure
        spec,
        design: NominalDesign | None = None,
    ):
        from mrm.scenarios import generators  # scenario builders only - no plant import
        pl = self.assembly_procedure_plan(spec, design)
        dt = spec.tick_s * pl["period_ticks"]
        n_l = spec.n_lines
        t_k, vals = [0.0], [np.ones(n_l)]
        for (a, b, gi, si) in pl["schedule"]:
            m = pl["sets"][si].astype(float)
            t_k += [a * dt - 0.5 * dt, a * dt - 0.25 * dt]
            vals += [vals[-1], m]
            t_k += [b * dt, b * dt + 0.25 * dt]
            vals += [m, np.ones(n_l)]
        tv = np.array(t_k)
        v = np.array(vals).T                                  # (L, n)
        # the note text is part of the scenario fingerprint - keep it as it is
        comps = (generators.assembly_linear_table("laser.line_enable", tv, v[None, :, :], absolute=True, label="factory_lines",
                                provenance="assumed", note="factory line coding (07 P1-1)"),)
        return generators.Scenario(name="factory_cal", components=comps,
                                   defaults={"thermal.t_base_k": self.ambient_c + 273.15},
                                   description="simulated factory heater sweep with line coding")


# store noisy measured resonance crossings and their fitted labels.
# code, w, line, order, height, and floor have shape (B, N, E), with NaN or -1 for empty event slots.
# code is the up-sweep resonance maximum.
# w is its drive coordinate.
# line is the chosen line index, or -1 if undecoded.
# order comes from the pattern fit, relative to the first FSR.
# height and floor are monitor codes.
# fsr_hz and scale have shape (B, N).
# ok marks confidence in the pattern fit when a line grid exists.
# coding disagreements go to notes.
# without a grid, ok follows whether line_coding is enabled.
# t_cal_c contains one temperature per world from the first temperature sensor, or NaN without one.
# q is drive exponent.
# code_max and ambient_c record converter range and station setting.
@dataclass
class FactoryCalTable:
    code: np.ndarray
    w: np.ndarray
    line: np.ndarray
    order: np.ndarray
    height: np.ndarray
    floor: np.ndarray
    ok: np.ndarray
    fsr_hz: np.ndarray
    scale: np.ndarray
    t_cal_c: np.ndarray
    q: int
    code_max: int
    ambient_c: float
    notes: list = field(default_factory=list)

    # (w (K,), line (K,)) of the recorded resonances of ring n, sorted by drive.
    def helper_sorted_ring_events(
        self: FactoryCalTable,  # self = calibration (mixed units) - measured heater crossings and inferred optical-line labels - type FactoryCalTable
        b: int,
        n: int,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
    ]:
        sel = np.isfinite(self.w[b, n])
        w, ln = self.w[b, n][sel], self.line[b, n][sel]
        o = np.argsort(w)
        return (
            w[o],
            ln[o],
        )

    # Drive of the lowest-order resonance of `line` for ring n at or above `w_min` (NaN if none).
    # the drive is shifted for the die temperature - dw = -(t_die - t_cal) s0 / (dlambda/dw), with s0 and the tuning from the nominal design (dlambda_dt_nominal, heater_nominal, optics_nominal).
    # Without them there is no shift.
    def physics_predicted_drive(
        self: FactoryCalTable,  # self = calibration (mixed units) - measured heater crossings and inferred optical-line labels - type FactoryCalTable
        b: int,
        n: int,
        line: int,
        *,
        t_die_c: float | None = None,
        design: NominalDesign | None = None,
        w_min: float = 0.0,
    ) -> float:
        w, line_labels = self.helper_sorted_ring_events(b, n)
        shift = 0.0
        if (t_die_c is not None and design is not None and np.isfinite(self.t_cal_c[b]) and design.s0_m_per_k
                and design.physics_tuning_m_per_w_drive):
            shift = -(t_die_c - float(self.t_cal_c[b])) * design.s0_m_per_k / design.physics_tuning_m_per_w_drive
        candidates = w[(line_labels == line)] + shift
        candidates = candidates[candidates >= w_min]
        return float(candidates.min()) if candidates.size else float("nan")


# decode the first temperature sensor to a per-world Celsius array, or scalar NaN without a sensor.
def _helper_die_temperature_c(
    sensors,
    spec,
) -> float:
    if not spec.temp_sensors:
        return float("nan")
    ts = spec.temp_sensors[0]
    code = np.asarray(sensors[ts.channel], dtype=float)
    return code[:, 0] * ts.lsb_k + ts.offset_c


# Which reference resonances have a partner in a line-coding sweep, after a common drive shift |d| <=
# max_shift (the ms thermal tail of the previous sweep warms the ring, so a later sweep finds every resonance at a slightly lower drive).
# the shift matches the most events - ties go to the smaller |d|.
# max_shift must stay below half the smallest resonance spacing, or a shift by one resonance aliases the labels.
def _helper_match_shifted_events(
    w_ref: np.ndarray,
    w_sub: np.ndarray,
    tol: float,
    max_shift: float,
) -> np.ndarray:
    if w_sub.size == 0 or w_ref.size == 0:
        return np.zeros(w_ref.size, bool)
    best = (-1, np.inf, 0.0)
    for drive_shift in np.linspace(-max_shift, max_shift, 41):
        distances = np.abs(w_ref[:, None] - (w_sub[None,
            :] + drive_shift)).min(axis=0)       # each sub event to its nearest ref
        matched = distances <= tol
        key = (int(matched.sum()), abs(drive_shift) + float(distances[matched].sum()) * 1e-3)
        if key[0] > best[0] or (key[0] == best[0] and key[1] < best[1]):
            best = (key[0], key[1], drive_shift)
    drive_shift = best[2]
    return np.array([np.any(np.abs(w_sub + drive_shift - x) <= tol) for x in w_ref])


# run a sensor-only factory sweep and return a table for all B worlds.
# plant is a CalBench with procedure.scenario(spec), or a callable bench factory carrying .spec.
# read block-mean monitor codes, die-temperature codes, and applied heater codes.
# never read Truth.
# each group sweeps from w=0 in steps of dw per controller period.
# RampFSM detects a rise above the floor followed by a fall.
# park swept rings between lines, approached from below.
# a ring left at zero can self-heat onto a foreign line and dim downstream light.
# unswept rings hold zero.
# jointly fit all-lines crossings after helper_drop_first_resonance removes captured-start landings when possible.
# line-coding sweeps identify enabled crossings within 0.3 of the smallest spacing after a shared shift.
# thermal tails can shift or hide crossings, so coding is a cross-check.
# a confident pattern fit supplies labels.
# otherwise retain coding labels and leave the ring not ok.
# report disagreements in notes.
# additional table noise uses procedure.seed.
def assembly_factory_cal_table(
    plant,
    procedure: FactoryProcedure | None = None,
) -> FactoryCalTable:
    from mrm.control.api import Observation
    from mrm.control.baselines.ramp_acquire import (
        ST_HOLD,
        RampFSM,
        RampParams,
        helper_monitor_mean_with_clip_flag,
    )
    procedure_values = FactoryProcedure() if procedure is None else procedure
    if callable(plant) and not isinstance(plant, CalBench):
        spec_probe = getattr(plant, "spec", None)
        if spec_probe is None:
            raise TypeError("factory_cal: a bench factory must carry the ControllerSpec as .spec")
        bench = plant(procedure_values.assembly_station_scenario(spec_probe))
    else:
        bench = plant
    spec = bench.spec
    design = assembly_nominal_design(spec)
    plan = procedure_values.assembly_procedure_plan(spec, design)
    B, N, L = spec.n_batch, spec.n_rings, spec.n_lines
    n_events = procedure_values.n_events if procedure_values.n_events is not None else L + 1
    acquisition = RampFSM(spec, RampParams(dw_up=plan["dw"], start_delay_s=0.0), design)
    acquisition.state[:] = ST_HOLD                      # every ring holds code 0 until its sweep
    E = 2 * L + 4
    sweep_records = {}                                   # (group, set) -> (B, N, E) drive of the events
    park = np.zeros((B, N))                     # off-line park of each swept ring (floor after its resonance 0)
    controller_ticks = plan["period_ticks"]
    codes = np.zeros((B, N), np.int64)
    t_cal = []
    y_prev = None
    schedule = {a: (a, b, gi, si) for (a, b, gi, si) in plan["schedule"]}
    active = None
    k_period = 0
    while k_period < plan["total_periods"]:
        bench.physics_advance_with_commands({"tx.heater": codes}, controller_ticks)
        k_period += 1
        sensors, new = bench.io_sample_sensors()
        obs = Observation(int(k_period * controller_ticks), spec.tick_s, {c: sensors[c] for c in spec.helper_sensor_channels},
                          {c: new[c] for c in spec.helper_sensor_channels})
        y, valid, clip = helper_monitor_mean_with_clip_flag(obs, y_prev)
        y_prev = y
        die_temp_c = _helper_die_temperature_c(sensors, spec)
        if np.all(np.isfinite(die_temp_c)) and np.any(die_temp_c != spec.temp_sensors[0].offset_c):
            t_cal.append(die_temp_c)
        if k_period in schedule:
            a, b_end, gi, si = schedule[k_period]
            mask = np.zeros((B, N), bool)
            mask[:, plan["groups"][gi]] = True
            acquisition.helper_start_map_sweep(mask, w_from=0.0, w_hi=procedure_values.w_max, n_events=n_events)
            active = (gi, si, b_end, mask)
        codes = acquisition.helper_update_acquisition(y, valid, clip)
        if active is not None:
            gi, si, b_end, mask = active
            done = np.all((acquisition.state[mask] == ST_HOLD)) or k_period >= b_end
            if done:
                sweep_records[(gi, si)] = (acquisition.ev_w.copy(), acquisition.ev_y.copy(),
                    acquisition.ev_floor.copy())
                # park the swept rings between lines (approached from below, as the bank map of the WDM supervisor) - a ring left at code 0 can sit on a foreign line by self-heating and dim it for the rings behind it on the bus
                if si == 0:
                    for b in range(B):
                        for n in plan["groups"][gi]:
                            floor_drives = acquisition.ev_wfloor[b, n]
                            park[b, n] = float(floor_drives[1]) if acquisition.ev_n[b,
                                n] >= 2 and np.isfinite(floor_drives[1]) else 0.0
                acquisition.helper_park_rings_from_below(mask, park)
                active = None
    # decode the recorded sweeps into the table
    stored_drive = np.full((B, N, E), np.nan)
    stored_height = np.full((B, N, E), np.nan)
    stored_floor = np.full((B, N, E), np.nan)
    line = np.full((B, N, E), -1, np.int64)
    order = np.zeros((B, N, E), np.int64)
    ok = np.zeros((B, N), bool)
    fsr = np.full((B, N), np.nan)
    scale = np.full((B, N), np.nan)
    rng = np.random.default_rng(procedure_values.seed)
    grid = getattr(spec, "line_grid_hz", None)
    notes = []
    # joint pattern fit of every ring's all-lines sweep, per world (one FSR and curvature for the bank)
    bank = {}
    if grid is not None:
        for b in range(B):
            ring_events = []
            for n in range(N):
                gi = next(i for i, g in enumerate(plan["groups"]) if n in g)
                all_lines_record = sweep_records.get((gi, 0))
                e = all_lines_record[0][b, n] if all_lines_record is not None else np.zeros(0)
                ring_events.append(np.sort(e[np.isfinite(e)]))
            fits = solver_label_bank_by_pattern(helper_drop_first_resonance(ring_events, L), grid, fsr_range_hz=helper_fsr_prior_hz(design),
                                         exponents=helper_law_exponents(design, acquisition.q))
            bank[b] = [helper_with_first_resonance(fits[n], ring_events[n], grid) for n in range(N)]
    for gi, rings in enumerate(plan["groups"]):
        rec = sweep_records.get((gi, 0))
        if rec is None:
            continue
        base, base_y, base_f = rec
        for b in range(B):
            for n in rings:
                sel = np.isfinite(base[b, n])
                o = np.argsort(base[b, n][sel])
                w_all = base[b, n][sel][o]
                k = w_all.size
                if k == 0:
                    continue
                stored_height[b, n, :k] = base_y[b, n][sel][o]
                stored_floor[b, n, :k] = base_f[b, n][sel][o]
                if procedure_values.table_noise_codes > 0:
                    cd = helper_code_from_drive(w_all, design.code_max, acquisition.q) + rng.normal(0.0,
                        procedure_values.table_noise_codes, k)
                    w_all = np.sort(helper_drive_from_code(np.clip(cd, 0, design.code_max), design.code_max, acquisition.q))
                stored_drive[b, n, :k] = w_all
                sp = np.diff(w_all)
                tol = 0.3 * (sp.min() if sp.size else 0.05)
                coding_labels = np.zeros(k, np.int64)
                for si in range(1, len(plan["sets"])):
                    e = sweep_records.get((gi, si))
                    if e is None:
                        continue
                    we = e[0][b, n][np.isfinite(e[0][b, n])]
                    hit = _helper_match_shifted_events(w_all, we, tol, 0.45 * (sp.min() if sp.size else 0.05))
                    coding_labels |= hit.astype(np.int64) << (si - 1)
                coding_labels = np.where(coding_labels < L, coding_labels, -1)
                line[b, n, :k] = coding_labels if procedure_values.line_coding else -1
                if grid is not None:
                    fit = bank[b][n]
                    order[b, n, :k] = fit["orders"]
                    fsr[b, n] = fit["fsr_hz"]
                    scale[b, n] = fit["scale"]
                    # the line coding is the model-free check of the pattern labels.
                    # it is fragile - the ms thermal tail of the previous sweep shifts a later sweep's resonances to lower drive (by up to about half a spacing at w ~ 0.5) and can leave the ring captured at w = 0 (a lost resonance decodes as line 0).
                    # a confident pattern fit over a full FSR (the empty gap) is therefore the label source - a disagreement is reported in the notes.
                    # Without a confident fit the coding labels are kept and the ring is not ok.
                    agreement_fraction = float(np.mean(fit["lines"] == coding_labels)) if procedure_values.line_coding else 1.0
                    ok[b, n] = bool(fit["ok"])
                    if fit["ok"] or not procedure_values.line_coding:
                        line[b, n, :k] = fit["lines"]
                    if procedure_values.line_coding and agreement_fraction < 1.0:
                        notes.append(f"world {b} ring {n}: line coding {coding_labels.tolist()} vs pattern "
                                     f"{fit['lines'].tolist()} (agreement {agreement_fraction:.2f}, fit rms {fit['rms']:.3g}, "
                                     f"ambiguity {fit['ambiguity']:.3g}) -> {'pattern' if ok[b, n] else 'unresolved'}")
                else:
                    ok[b, n] = procedure_values.line_coding
    code = np.where(np.isfinite(stored_drive), helper_code_from_drive(np.nan_to_num(stored_drive), design.code_max,
        acquisition.q), -1)
    calibration_temp_c = np.nanmean(np.array(t_cal), axis=0) if t_cal else np.full(B, np.nan)
    return FactoryCalTable(code=code, w=stored_drive, line=line, order=order, height=stored_height,
        floor=stored_floor, ok=ok, fsr_hz=fsr,
                           scale=scale, t_cal_c=np.asarray(calibration_temp_c, float).reshape(B), q=acquisition.q,
                               code_max=design.code_max,
                           ambient_c=procedure_values.ambient_c, notes=notes)
