# fitting

One fit routine per calibration group. Each takes the problems built in [../protocols/](../protocols/README.md), fits and profiles them with [../core.py](../core.py) and [../profiles.py](../profiles.py), picks the nominal hypothesis, and returns the decision for each preset leaf that [../preset.py](../preset.py) writes. Look here for the rules that decide which hypothesis wins and whether a fitted value is labelled calibrated. The cost every fit minimizes is in [the parent README](../README.md).

`CAL-n` is the ID of a calibration target in [../../validation/targets/](../../validation/targets/README.md). A thermo-optic world is one choice of the preset's `uncertainty.thermo_optic` entry: `H_solver` (the nominal, a tuning slope that rises with temperature) or `H86` (a constant 86 pm/K).

## Files

| File | What it does |
| --- | --- |
| [\_\_init\_\_.py](__init__.py) | package comment only |
| [records.py](records.py) | `LeafDecision`, `GroupResult`, `CalibrationRun`, the group order and thresholds, and reading and writing the JSON fit record |
| [decisions.py](decisions.py) | rules shared by every group: reject hypotheses, break ties, combine profile intervals, decide whether a leaf earns the calibrated label |
| [heater.py](heater.py) | heater group (CAL-3a, CAL-3b, CAL-4), with one alternative per thermo-optic world |
| [coupling.py](coupling.py) | coupling_er group (CAL-1, CAL-2), and the conditional fits of the composed worlds |
| [devices.py](devices.py) | offset, junction, eo, monitor, modulation_depth, dac and laser groups |

## Symbols

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $`\chi^2`$ | cost of a fit at its minimum | 1 |
| $`\Delta`$ | $`\chi^2`$ of a hypothesis minus the best $`\chi^2`$ of the group | 1 |
| $`B`$ | Birge ratio $`\max(1, \chi^2/\mathrm{dof})`$ of the best hypothesis, with dof the degrees of freedom | 1 |
| $`f`$ | width of the 95 % profile hull over the prior width (`width_frac`) | 1 |

## records.py

Constants used by the rules below: `REJECT_LR` = 0.05 and `TIE_DCHI2` = 0.01. `assembly_context_from_decisions` collects the written leaf values of earlier groups, so that a group never sees its own or a later group's values.

## decisions.py

| Function | What it computes |
| --- | --- |
| `_validation_rejected_hypotheses` | rule 1: a hypothesis is rejected when $`e^{-\Delta / (2B)} < 0.05`$ |
| `_helper_best_hypothesis` | first listed hypothesis with $`\chi^2 \le \chi^2_\mathrm{min} + 0.01`$ |
| `_helper_interval_hull` | $`[\min_h x_{\mathrm{lo},h},\ \max_h x_{\mathrm{hi},h}]`$ over the given intervals |
| `_validation_parameter_range` | rule 2: takes the hull of the 95 % profile intervals of the non-rejected hypotheses, counts the disjoint pieces of their union, and sets calibrated when $`f \le 0.5`$, no interval reaches a prior bound, the union is one piece, and the prior range was declared (not fit bounds only) |
| `_validation_target_tolerances` | removes the calibrated label when any target of the fit misses its tolerance |

`_assembly_leaf_decision` builds the `LeafDecision`: the fitted value is written, and the provenance becomes calibrated only if rule 2 and the tolerance gate pass; otherwise the leaf keeps its previous provenance. `_solver_fit_hypotheses` and `_solver_profile_leaves` loop the core fit and the profile over hypotheses and leaf parameters. `_io_fit_revision` reads the git commit.

## How each group chooses

| Group | Targets | Nominal hypothesis | What is written |
| --- | --- | --- | --- |
| heater | CAL-3a, CAL-3b, CAL-4 | best non-rejected droop transfer in the `H_solver` world | $`P_\mathrm{FSR}`$ (heater power per free spectral range), cold resistance, heater self ratio; the `H86` world's values as alternative `cal_h86` |
| coupling_er | CAL-1, CAL-2 | `under/dispersion/floor` unless rejected | $`Q_L`$, `alpha_other`, the dispersion (leaf value, solver value kept as alternative), world alternatives |
| offset | CAL-7 | `cold_cavity` (only one) | resonance offset |
| junction | CAL-5 | `analytic/p_in_4dbm` | junction efficiency; the $`P_\mathrm{in} \to 0`$ fit as alternative `cal5_p_in_0` |
| eo | CAL-10 | `rs_free` unless rejected | series resistance |
| monitor | CAL-8 | `setpoint=half_max` unless rejected | monitor gain scale; other non-rejected set-points as alternatives |
| modulation_depth | CAL-14 | `mode=oracle` | drive swing, only if the fit is within the CAL-14 tolerance |
| dac | CAL-9a, CAL-9b, CAL-9c | best $`\chi^2`$ | heater full-scale voltage and per-ring sigma scale, only if every target passes |
| laser | CAL-12b | `gaussian_die_plus_line` (only one) | line offset and sigma scale |

## heater.py

`_solver_fit_heater` has no equations of its own. Per leaf it takes the profile hull over the nominal world's hypotheses, and for each other thermo-optic world (`HEATER_WORLDS`) it stores that world's best fit as an alternative, labelled from that world's own profiles.

## coupling.py

| Function | What it computes |
| --- | --- |
| `_solver_fit_coupling_er` | after the free fits, refits the nominal hypothesis with $`Q_L`$ held at the centre of the loaded-Q interval (CAL-1), $`Q_\mathrm{mid} = \tfrac12 (a + b)`$, and takes that fit as nominal when $`\chi^2_\mathrm{centred} - \chi^2_\mathrm{free} < 0.5`$ |
| `solver_coupling_worlds` | for each world in `COUPLING_WORLDS`: holds the shared leaves at the nominal fit, minimizes the same $`\chi^2`$ over the world's own leaves, and profiles them; the calibrated label still comes from the unconditional profiles |

`_assembly_coupling_decisions` and `_assembly_world_alternatives` attach those results to the leaf decisions. `io_refresh_coupling_worlds` recomputes the decisions and worlds from a saved record without refitting the hypotheses.

## devices.py

| Function | What it computes |
| --- | --- |
| `_solver_fit_modulation_depth` | the fit reaches the modulation-depth target (CAL-14) when $`\lvert p - y \rvert \le`$ the target tolerance; if not, the swing leaf keeps its previous value |
| `_helper_first_drive_crossing` | first rising crossing of a relOMA level $`T`$ (relOMA is the optical modulation amplitude divided by the input power) in a scan sorted by setting $`x`$: $`x = x_0 + \frac{T - y_0}{y_1 - y_0} (x_1 - x_0)`$ between the bracketing rows, and the depth by the same fraction |
| `_assembly_modulation_scan_summary` | applies that crossing to each scan (swing at preset efficiency, efficiency scale at 1.3 Vpp, swing at each alternative efficiency) at the target and at target minus tolerance; `depth` is the median of the crossing depths |
| `_validation_modulation_power` | the other reading of CAL-14: $`P_\mathrm{dBm} = 10 \log_{10}(P_\mathrm{line} / 1\,\mathrm{mW})`$ and $`\mathrm{OMA}_\mathrm{dBm} = \mathrm{relOMA}_\mathrm{dB} + P_\mathrm{dBm}`$ (reported, not fitted) |

The other group routines (`_solver_fit_offset`, `_solver_fit_junction`, `_solver_fit_eo`, `_solver_fit_monitor`, `_solver_fit_dac`, `_solver_fit_laser`) follow the table above. The dac group uses 8 dies per prediction (4 with `--quick`) and profiles only the best hypothesis.
