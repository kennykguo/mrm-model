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
# nominal capture margin is about 4000 codes in lightmatter_2026_eight_ring_transmitter.
# probe_step/fine_step cool toward peak.
# relock_step heats afterward.
# relock_guard_codes ignores foreign captures below the fold code plus a guard, default half nominal hysteresis.
# fold_frac detects a large monitor collapse.
# min_peak_frac rejects tiny maxima.
# jump_frac marks a sufficient rise during return.
# a fold can leave lightmatter_2026_eight_ring_transmitter about 1 nm blue with only a few percent peak signal - hot-branch landing can exceed 0.3 of peak.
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
# that branch extends about h^2/(2*G*P_pk), or 10 pm in lightmatter_2026_eight_ring_transmitter, beyond the peak.
# heating then returns the ring to the stable side without a fold.
# a larger drop indicates a fold to the blue branch, about 1.2 nm away in lightmatter_2026_eight_ring_transmitter.
# relock heats the ring and ignores resonances below fold_code+relock_guard_codes.
# this guard avoids capture by an adjacent order or a foreign line.
# RELOCK (heat) - after the resonance is seen (a rise of jump_frac x peak above the running minimum), the first step whose code falls while heating means the stable side - hand over at f* of the peak.
# axes - B = worlds, N = rings.
def _helper_acquisition_step(
    state: np.ndarray,  # state = s (1) - acquisition or lock state code of each ring - type int64 ndarray, shape (B, N)
    u: np.ndarray,  # u = u (codes) - heater command applied at the previous step - type float64 ndarray, shape (B, N)
    y: np.ndarray,  # y = y (ADC codes) - monitor measurement - type float64 ndarray, shape (B, N)
    ok: np.ndarray,  # ok = ok (1) - rings with a valid, unclipped measurement - type bool ndarray, shape (B, N)
    mem: dict,  # mem = memory (mixed units) - per-ring acquisition records updated in place - type dict[str, np.ndarray], each shape (B, N)
    frac: np.ndarray,  # frac = f* (1) - nominal target fraction of the net peak - type float64 ndarray, shape (1, N) broadcast to (B, N)
    y_zero: np.ndarray,  # y_zero = y_0 (ADC codes) - nominal monitor reading without light - type float64 ndarray, shape (1, N) broadcast to (B, N)
    y_pk_nom: np.ndarray,  # y_pk_nom = y_pk (ADC codes) - nominal monitor peak - type float64 ndarray, shape (1, N) broadcast to (B, N)
    sigma_y: np.ndarray,  # sigma_y = sigma_y (ADC codes) - nominal monitor noise - type float64 ndarray, shape (1, N) broadcast to (B, N)
    gyu: np.ndarray,  # gyu = dy/du (ADC codes per heater code) - nominal operating-point monitor slope - type float64 ndarray, shape (1, N) broadcast to (B, N)
    a: "Acquisition",  # a = settings (mixed units) - acquisition step sizes and detection fractions - type Acquisition
    code_min: float,  # code_min = u_min (codes) - lowest heater code - type float
    code_max: float,  # code_max = u_max (codes) - highest heater code - type float
) -> tuple[
    np.ndarray,  # return[0] = state (1) - next acquisition or lock state code - type int64 ndarray, shape (B, N)
    np.ndarray,  # return[1] = u_cmd (codes) - heater command clipped to the code range - type float64 ndarray, shape (B, N)
    np.ndarray,  # return[2] = handoff (1) - rings that enter LOCK at this step - type bool ndarray, shape (B, N)
]:
    acquisition_state = state.copy()
    command_codes = u.copy()
    # net monitor above the no-light level, and the nominal net peak.
    net = y - y_zero
    pk_nom = y_pk_nom - y_zero
    ymax, ypk, seen, y_prev, u_fold, u_end = (
        mem[k] for k in ("ymax", "ypk", "seen", "y_prev", "u_fold", "u_end")
    )
    # ramp up (cold) - to the nominal lock code + margin, then probe downwards
    ramping = state == ST_RAMP
    command_codes = np.where(ramping, np.minimum(u + a.ramp_step, u_end), command_codes)
    # a ramp that reaches u_end starts the downward probe with cleared probe records.
    done = ramping & (command_codes >= u_end)
    acquisition_state = np.where(done, ST_PROBE, acquisition_state)
    ymax[...] = np.where(done, 0.0, ymax)
    mem["probe_n"][...] = np.where(done, 0, mem["probe_n"])
    mem["slope_max"][...] = np.where(done, 0.0, mem["slope_max"])
    # probe
    # probing rings with a valid sample measure the monitor rise per code moved since the last probe step.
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
    # peak passage is a fall of more than max(5*sigma_y, 2e-4*peak) that stays above fold_frac of the maximum, and a larger fall is a fold.
    ymax[...] = np.where(probing, np.maximum(ymax, net), ymax)
    big = probing & (ymax > a.min_peak_frac * pk_nom)
    drop = np.maximum(5.0 * sigma_y, 2e-4 * ymax)
    fold = big & (net < a.fold_frac * ymax)
    passed = big & ~fold & (net < ymax - drop)
    # both outcomes record the peak and enter RELOCK, and only a fold sets the guard code u_fold and must see the resonance again.
    ypk[...] = np.where(fold | passed, ymax + y_zero, ypk)
    u_fold[...] = np.where(fold, u, np.where(passed, -np.inf, u_fold))
    acquisition_state = np.where(fold | passed, ST_RELOCK, acquisition_state)
    seen[...] = np.where(passed, True, np.where(fold, False, seen))
    # fast probe steps while rising steeply or below min_peak_frac of the nominal peak, otherwise fine steps.
    step = np.where(rising | (ymax < a.min_peak_frac * pk_nom), a.probe_step, a.probe_fine_step)
    command_codes = np.where(probing & ~fold & ~passed, u - step, command_codes)
    mem["last_step"][...] = np.where(probing & ~fold & ~passed, step, mem["last_step"])
    ymin = ymax  # in RELOCK, ymax holds the running minimum since the fold
    ymin[...] = np.where(fold, net, ymin)
    # a probe that reaches the lowest code has run out of heater range.
    fail = (state == ST_PROBE) & (command_codes <= code_min)
    acquisition_state = np.where(fail, ST_FAIL, acquisition_state)
    # relock
    # relocking rings with a valid sample arm only above the fold code plus relock_guard_codes.
    relocking = (state == ST_RELOCK) & ok
    pk_net = ypk - y_zero
    armed = relocking & (u >= u_fold + a.relock_guard_codes)
    ymin[...] = np.where(
        relocking & ~seen & ~armed, net, np.where(relocking & ~seen, np.minimum(ymin, net), ymin)
    )
    # the resonance is seen after a rise of jump_frac of the peak above the running minimum.
    seen[...] = np.where(armed & (net > ymin + a.jump_frac * pk_net), True, seen)
    # a fold during the return (the thermal lag carried the ring past the fold) - the code collapses below fold_frac x peak in one step - treat it as a fold, not as the stable side
    refold = relocking & seen & (net < a.fold_frac * pk_net) & ((y_prev - y) > 0.3 * pk_net)
    seen[...] = np.where(refold, False, seen)
    u_fold[...] = np.where(refold, u, u_fold)
    ymin[...] = np.where(refold, net, ymin)
    # a falling reading after the resonance means the stable side, handed over at the target fraction f* of the peak.
    falling = relocking & seen & (y < y_prev)
    handoff = falling & (net <= frac * pk_net)
    acquisition_state = np.where(handoff, ST_LOCK, acquisition_state)
    # other relocking rings keep heating, and reaching the highest code has run out of heater range.
    command_codes = np.where(relocking & ~handoff, u + a.relock_step, command_codes)
    fail2 = (state == ST_RELOCK) & (command_codes >= code_max)
    acquisition_state = np.where(fail2 & ~handoff, ST_FAIL, acquisition_state)
    return (
        acquisition_state,
        np.clip(command_codes, code_min, code_max),
        handoff,
    )


# (y (B, N) float codes, ok (B, N) bool, n (B, N) samples) from a monitor observation.
# axes - B = worlds, N = rings.
def _helper_monitor_measurement(
    obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    mode: str,  # mode = measurement (1) - mean for the block mean or latest for the last released sample - type str
) -> tuple[
    np.ndarray,  # return[0] = y (ADC codes) - monitor block mean or latest sample, not a measurement where n is zero - type float64 ndarray, shape (B, N)
    np.ndarray,  # return[1] = ok (1) - at least one sample, monitor_valid where published and no ADC over-range - type bool ndarray, shape (B, N)
    np.ndarray,  # return[2] = n (samples) - released monitor samples per ring - type int64 ndarray, shape (B, N)
]:
    sample_count = np.asarray(obs.sensors["tx.monitor.count"]).astype(np.int64)
    samples = np.asarray(obs.sensors["tx.monitor.samples"]).astype(float)
    max_samples = samples.shape[-1]
    sample_mask = np.arange(max_samples)[None, None, :] < sample_count[..., None]
    # latest - the last released sample of each ring.
    if mode == "latest":
        # index of the last released sample, clipped to the buffer for rings without samples.
        latest_index = np.clip(sample_count - 1, 0, max_samples - 1)
        y = np.take_along_axis(samples, latest_index[..., None], axis=-1)[..., 0]
    else:
        # mean - block mean of the released samples, with a count floor of one for empty rings.
        y = np.where(sample_mask, samples, 0.0).sum(axis=-1) / np.maximum(sample_count, 1)
    ok = sample_count > 0
    # a published monitor-validity flag further restricts the valid rings.
    try:
        ok &= np.asarray(obs.sensors["monitor_valid"]).astype(bool)
    except KeyError:
        # without a validity flag every ring with a sample stays valid.
        pass
    # a clipped (over-range) sample is not valid.
    try:
        ok &= ~np.asarray(obs.sensors["adc_overrange"]).astype(bool)
    except KeyError:
        # without an over-range flag no sample counts as clipped.
        pass
    return (
        y,
        ok,
        sample_count,
    )
