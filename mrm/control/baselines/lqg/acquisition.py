# Acquire a ring and unpack fresh measurements for the observer.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrm.control.api import Observation
from mrm.control.baselines.lqg.design import (
    ST_FAIL,
    ST_LOCK,
    ST_PROBE,
    ST_RAMP,
    ST_RELOCK,
)


# configure the one-time nominal-model handoff, with step sizes in heater codes per update.
# warm assumes a stable-side start.
# probe_peak requests a downward peak measurement before lock.
# cold first ramps to nominal lock code plus ramp_margin_codes.
# missing margin uses 1.5*nominal_hysteresis+1000 codes, accounting for capture and the slow package tail.
# nominal capture margin is about 4000 codes in g26.
# probe_step/fine_step cool toward peak.
# relock_step heats afterward.
# relock_guard_codes ignores foreign captures below the fold code plus a guard, default half nominal hysteresis.
# fold_frac detects a large monitor collapse.
# min_peak_frac rejects tiny maxima.
# jump_frac marks a sufficient rise during return.
# a fold can leave g26 about 1 nm blue with only a few percent peak signal - hot-branch landing can exceed 0.3 of peak.
# thresholds are design choices.
@dataclass(frozen=True)
class Acquisition:
    start: str = "warm"
    probe_peak: bool = False
    ramp_step: float = 40.0
    ramp_margin_codes: float | None = None
    probe_step: float = 10.0
    probe_fine_step: float = 2.0
    relock_step: float = 40.0
    relock_guard_codes: float | None = None
    fold_frac: float = 0.6
    min_peak_frac: float = 0.15
    jump_frac: float = 0.25


# one vectorized acquisition step over (B, N) (module comments).
# `mem` holds the per-ring memory arrays ymax, ypk, seen, y_prev, u_fold, u_end (updated in place).
# returns (state, u_cmd, handoff (bool)).
# PROBE (cool along the self-locked branch) - fast steps while the code still rises by more than 30 % of the nominal operating-point slope |dy/du| (`gyu`, codes per code) per code moved, fine steps near the top.
# detect peak passage when the code falls by more than max(5*sigma_y, 2e-4*peak).
# the reading must remain above fold_frac times the running maximum.
# this leaves the ring just beyond the peak on the stable branch.
# that branch extends about h^2/(2*G*P_pk), or 10 pm in g26, beyond the peak.
# heating then returns the ring to the stable side without a fold.
# a larger drop indicates a fold to the blue branch, about 1.2 nm away in g26.
# relock heats the ring and ignores resonances below fold_code+relock_guard_codes.
# this guard avoids capture by an adjacent order or a foreign line.
# RELOCK (heat) - after the resonance is seen (a rise of jump_frac x peak above the running minimum), the first step whose code falls while heating means the stable side - hand over at f* of the peak.
def _helper_acquisition_step(
    state,
    u,
    y,
    ok,
    mem: dict,
    frac,
    y_zero,
    y_pk_nom,
    sigma_y,
    gyu,
    a: "Acquisition",
    code_min,
    code_max,
):
    acquisition_state = state.copy()
    command_codes = u.copy()
    net = y - y_zero
    pk_nom = y_pk_nom - y_zero
    ymax, ypk, seen, y_prev, u_fold, u_end = (
        mem[k] for k in ("ymax", "ypk", "seen", "y_prev", "u_fold", "u_end")
    )
    # ramp up (cold) - to the nominal lock code + margin, then probe downwards
    ramping = state == ST_RAMP
    command_codes = np.where(ramping, np.minimum(u + a.ramp_step, u_end), command_codes)
    done = ramping & (command_codes >= u_end)
    acquisition_state = np.where(done, ST_PROBE, acquisition_state)
    ymax[...] = np.where(done, 0.0, ymax)
    mem["probe_n"][...] = np.where(done, 0, mem["probe_n"])
    mem["slope_max"][...] = np.where(done, 0.0, mem["slope_max"])
    # probe
    probing = (state == ST_PROBE) & ok
    last = np.maximum(mem["last_step"], 1.0)
    have = mem["probe_n"] > 0  # a slope needs a previous probe sample
    monitor_rise_per_probe_code = np.where(have, (net - (y_prev - y_zero)) / last, np.inf)
    smax = mem["slope_max"]
    smax[...] = np.where(probing & have, np.maximum(smax, monitor_rise_per_probe_code), smax)
    mem["probe_n"][...] = np.where(probing, mem["probe_n"] + 1, mem["probe_n"])
    # use fast steps while the slope exceeds 30% of nominal and half the steepest measured slope.
    # near the peak, take fine steps so thermal lag can settle.
    # the fold lies only about h^2/(2*G*P_pk) beyond the peak.
    rising = (
        probing
        & (monitor_rise_per_probe_code > 0.3 * np.abs(gyu))
        & (monitor_rise_per_probe_code > 0.5 * smax)
    )
    ymax[...] = np.where(probing, np.maximum(ymax, net), ymax)
    big = probing & (ymax > a.min_peak_frac * pk_nom)
    drop = np.maximum(5.0 * sigma_y, 2e-4 * ymax)
    fold = big & (net < a.fold_frac * ymax)
    passed = big & ~fold & (net < ymax - drop)
    ypk[...] = np.where(fold | passed, ymax + y_zero, ypk)
    u_fold[...] = np.where(fold, u, np.where(passed, -np.inf, u_fold))
    acquisition_state = np.where(fold | passed, ST_RELOCK, acquisition_state)
    seen[...] = np.where(passed, True, np.where(fold, False, seen))
    step = np.where(rising | (ymax < a.min_peak_frac * pk_nom), a.probe_step, a.probe_fine_step)
    command_codes = np.where(probing & ~fold & ~passed, u - step, command_codes)
    mem["last_step"][...] = np.where(probing & ~fold & ~passed, step, mem["last_step"])
    ymin = ymax  # in RELOCK, ymax holds the running minimum since the fold
    ymin[...] = np.where(fold, net, ymin)
    fail = (state == ST_PROBE) & (command_codes <= code_min)
    acquisition_state = np.where(fail, ST_FAIL, acquisition_state)
    # relock
    relocking = (state == ST_RELOCK) & ok
    pk_net = ypk - y_zero
    armed = relocking & (u >= u_fold + a.relock_guard_codes)
    ymin[...] = np.where(
        relocking & ~seen & ~armed, net, np.where(relocking & ~seen, np.minimum(ymin, net), ymin)
    )
    seen[...] = np.where(armed & (net > ymin + a.jump_frac * pk_net), True, seen)
    # a fold during the return (the thermal lag carried the ring past the fold) - the code collapses below fold_frac x peak in one step - treat it as a fold, not as the stable side
    refold = relocking & seen & (net < a.fold_frac * pk_net) & ((y_prev - y) > 0.3 * pk_net)
    seen[...] = np.where(refold, False, seen)
    u_fold[...] = np.where(refold, u, u_fold)
    ymin[...] = np.where(refold, net, ymin)
    falling = relocking & seen & (y < y_prev)
    handoff = falling & (net <= frac * pk_net)
    acquisition_state = np.where(handoff, ST_LOCK, acquisition_state)
    command_codes = np.where(relocking & ~handoff, u + a.relock_step, command_codes)
    fail2 = (state == ST_RELOCK) & (command_codes >= code_max)
    acquisition_state = np.where(fail2 & ~handoff, ST_FAIL, acquisition_state)
    return (
        acquisition_state,
        np.clip(command_codes, code_min, code_max),
        handoff,
    )


# (y (B, N) float codes, ok (B, N) bool, n (B, N) samples) from a monitor observation.
def _helper_monitor_measurement(
    obs: Observation,
    mode: str,
):
    sample_count = np.asarray(obs.sensors["tx.monitor.count"]).astype(np.int64)
    samples = np.asarray(obs.sensors["tx.monitor.samples"]).astype(float)
    max_samples = samples.shape[-1]
    sample_mask = np.arange(max_samples)[None, None, :] < sample_count[..., None]
    if mode == "latest":
        latest_index = np.clip(sample_count - 1, 0, max_samples - 1)
        y = np.take_along_axis(samples, latest_index[..., None], axis=-1)[..., 0]
    else:
        y = np.where(sample_mask, samples, 0.0).sum(axis=-1) / np.maximum(sample_count, 1)
    ok = sample_count > 0
    try:
        ok &= np.asarray(obs.sensors["monitor_valid"]).astype(bool)
    except KeyError:
        pass
    try:
        ok &= ~np.asarray(obs.sensors["adc_overrange"]).astype(bool)
    except KeyError:
        pass
    return (
        y,
        ok,
        sample_count,
    )
