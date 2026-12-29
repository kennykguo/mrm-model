# register the shipped feedback, acquisition, bank-supervision, and model-based controllers.
# pi_lock.py defines pi_lock/pi_lock_c and shared monitor/gain helpers.
# its target is a configurable fraction of a measured drop peak on the stable flank.
# that fraction is a controller hyperparameter.
# read related modules as needed —
# dither_lockin and bias_dither estimate a response from injected dither.
# extremum_seeking follows drop-power changes toward a peak.
# feedforward adds die-temperature compensation.
# midranging splits bias/heater work.
# ramp_acquire sweeps for resonances.
# bitstat_lock uses comparator counts for eye centring.
# wdm_supervisor labels lines, assigns rings, sequences supply use, and applies barrel shifts.
# kalman_lqg and mpc use nominal linear models and a Kalman estimator.
# imports below run each module's registration.
# the registry loads this package on its first miss.
# fxp_pi uses a lazy module:Class path so its fixed-point module loads on first use.
# the Truth-fed validation oracle remains unregistered.
# see archive/docs/handoff/controllers_a.md, controllers_b.md, controllers_c.md, and hardware.md for design notes.
# docs/reference/ARCHITECTURE.md, section 6, lists the shipped controllers.
from mrm.control.baselines import (bias_dither, bitstat_lock, dither_lockin, dither_lockin_compiled,  # noqa: F401
                                   extremum_seeking, feedforward, kalman_lqg, midranging, mpc, pi_lock, ramp_acquire,
                                   wdm_supervisor)

from mrm.control.registry import assembly_register_controller

assembly_register_controller("fxp_pi", "mrm.control.fxp:FxpPi")

__all__ = ["bias_dither", "bitstat_lock", "dither_lockin", "dither_lockin_compiled", "extremum_seeking", "feedforward",
           "kalman_lqg", "midranging", "mpc", "pi_lock", "ramp_acquire", "wdm_supervisor"]
