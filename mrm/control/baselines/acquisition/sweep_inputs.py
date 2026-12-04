# configure a ramp sweep, check its controller schedule and average its monitor samples.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrm.control.api import ControllerSpec, Observation


# configure sweep steps, detection, target, lock gain, and retry policy.
# drive is w=(code/code_max)^q, with q=2 for assumed voltage/current laws and q=1 for power.
# None steps derive from granted nominal linewidth, otherwise use documented defaults.
# alpha=0.5 is a controller hyperparameter for peak height above background.
# CAL-8's reported lock
# current is 15–16 uA.
# this is an acquisition target, separate from PiLock's default fraction 0.7.
# dw_up/down/reapproach default to linewidth_drive/3.5, /10, /5, or 0.004/0.0015/0.003 without knowledge.
# detect_frac and jump_frac scale ADC full scale.
# drop_frac scales peak rise, with at least 0.01 full scale.
# lock_bw_hz sets integral crossover, default 3 kHz.
# nominal 3–13 us poles and about 10 us delay give about 70-degree margin.
# ramp-error estimate is ramp_rate/(2*pi*f_c), about 6 pm at 1616 degC/s and 70 pm/K.
# a periodic heater ramp reference run measured 3.6 pm maximum.
# see test_ctrl_b_ramp_aggressor.py.
# lost_frac/steps detect loss.
# max_retries bounds searches.
# retry_reset_s clears retry count after
# sustained lock, default 10 ms.
# relock_height_frac=0.4 rejects weak foreign-line peaks during relock.
# fail_rearm_s defaults to 5 ms for standalone controllers, or None for terminal FAIL.
# a supervisor controls rearming itself.
# w_start and w_lo/hi set initial drive and search window.
# rings selects active rings.
# others keep applied codes.
# start_delay_s defaults to 50 us after the first observation for turn-on self-heating.
# law is the fallback drive hypothesis, default voltage.
# all gains, thresholds, and intervals here are controller design choices.
@dataclass
class RampParams:
    alpha: float = 0.5
    dw_up: float | None = None
    dw_down: float | None = None
    dw_reapproach: float | None = None
    detect_frac: float = 0.05
    drop_frac: float = 0.15
    jump_frac: float = 0.08
    lock_bw_hz: float = 3000.0
    lost_frac: float = 0.15
    lost_steps: int = 20
    max_retries: int = 3
    retry_reset_s: float = 10e-3
    relock_height_frac: float = 0.4
    fail_rearm_s: float | None = 5e-3
    w_start: float | list = 0.0
    w_lo: float | list = 0.0
    w_hi: float | list = 1.0
    rings: list | None = None
    start_delay_s: float = 50e-6
    law: str = "voltage"
    side: str = "red"


# Block mean of the monitor samples released since the last step, (B, N) float, with the valid mask (at least one sample and monitor_valid) and the clip flag.
# Rings without a valid sample keep `prev` (or the latest).
# axes - B = worlds, N = rings.
def helper_monitor_mean_with_clip_flag(
    obs: Observation,  # obs = sample (mixed units) - released sensor readings, validity flags and applied settings at the controller edge - type Observation
    prev: np.ndarray | None = None,  # prev = y_prev (ADC codes) - previous block means kept by rings without a valid sample, or None to fall back to the latest reading - type float64 ndarray, shape (B, N), or None
) -> tuple[
    np.ndarray,  # return[0] = y (ADC codes) - monitor block mean, or the fallback reading where no valid sample arrived - type float64 ndarray, shape (B, N)
    np.ndarray,  # return[1] = valid (1) - at least one released sample and monitor_valid where published - type bool ndarray, shape (B, N)
    np.ndarray,  # return[2] = clip (1) - ADC over-range flag, all False when the interface does not publish it - type bool ndarray, shape (B, N)
]:
    samples = np.asarray(obs.sensors["tx.monitor.samples"], dtype=np.float64)
    sample_count = np.asarray(obs.sensors["tx.monitor.count"], dtype=np.int64)
    max_samples = samples.shape[-1]
    # sum only the first sample_count slots of each ring's sample buffer.
    sample_mask = np.arange(max_samples)[None, None, :] < sample_count[:, :, None]
    sample_sum = np.where(sample_mask, samples, 0.0).sum(axis=2)
    valid = sample_count > 0
    # a published monitor-validity flag further restricts which rings have a usable mean.
    if "monitor_valid" in obs.sensors:
        valid &= np.asarray(obs.sensors["monitor_valid"], dtype=bool)
    # block mean of the released samples - the count floor of one only guards rings already masked to NaN.
    y = np.where(valid, sample_sum / np.maximum(sample_count, 1), np.nan)
    # rings without a valid sample keep prev, or the latest released reading when no previous mean exists.
    fallback = np.asarray(obs.sensors["tx.monitor.latest"], dtype=np.float64) if prev is None else prev
    y = np.where(valid, y, fallback)
    # report no clipping when the interface does not publish an ADC over-range flag.
    clip = np.asarray(obs.sensors["adc_overrange"], dtype=bool) if "adc_overrange" in obs.sensors\
        else np.zeros_like(valid)
    return (
        y,
        valid,
        clip,
    )


# Refuse `controller_interface.schedule = round_robin` for a controller built on `RampFSM`.
# the FSM moves every ring's heater at every controller edge and reads the next monitor sample as the response at that drive.
# Under round_robin the engine applies only ring j % N at edge j, so the other rings' commands are never applied, and the sweeps and the lock integrator run on drives that the ring does not have.
def validation_simultaneous_schedule(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    who: str,  # who = name (1) - controller name that prefixes the error message - type str
) -> None:  # return = None - raises ValueError for any schedule other than simultaneous - type None
    # round_robin would leave the other rings' commands unapplied, so only simultaneous passes.
    if spec.schedule != "simultaneous":
        raise ValueError(f"{who}: controller_interface.schedule = {spec.schedule!r} is not supported (the ramp FSM "
                         f"assumes a command for every ring at every edge: simultaneous)")


# initialize independent heater-drive state for each world from a scalar or per-ring setting.
def assembly_world_ring_drives(
    drive: object,  # drive = w (normalized drive) - common drive or one value per ring - type array-like broadcast to ring count
    worlds: int,  # worlds = B (1) - number of independent controller realizations - type int scalar
    rings: int,  # rings = N (1) - number of heater drives per realization - type int scalar
) -> np.ndarray:  # return = drives (normalized drive) - writable values indexed first by world then ring - type float64 ndarray, shape (worlds, rings)
    ring_values = np.broadcast_to(np.asarray(drive, dtype=np.float64), (rings,))
    # copy the broadcast view so changing one world's drive leaves the other worlds independent.
    return np.broadcast_to(ring_values, (worlds, rings)).copy()
