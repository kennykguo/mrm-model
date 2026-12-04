# readability pass

[function-level rules and how to run the readability check](../../linting/README.md)


## what is the goal?

make every Python file under `mrm/` readable to an EE engineer who knows ODEs but is new to this codebase.
include `optics.py` and preserve the user's recent improvements. work sequentially, one file at a time.
do not use subagents. the earlier instruction to launch an agent for every file is superseded.

## how should the code read?

- use ASD-STE100 principles — short sentences, one idea per sentence, active voice, and consistent terms.
- prefer lowercase prose. use dashes instead of colons or semicolons in explanatory text.
- preserve Python syntax, API names, paths, scientific symbols, and correct unit capitalization.
- give each file a short introduction with its purpose and main entry points. use questions when helpful.
- explain non-obvious reasoning, units, array dimensions, timing, assumptions, and helper outputs.
- replace ambiguous local names with descriptive names. keep defined math names in small equations.
- retain names used by source-inspection checks. the LaTeX checks evaluate the Q solver's local `f`.
- split dense expressions only when evaluation order, aliasing, exceptions, and results stay identical.
- preserve clear code. avoid whole-file formatting, repetitive comments, and excessive explanations.

## what must stay the same?

public signatures, imports and exports, config keys, CLI flags, saved fields, channels, metrics, registry names,
metadata strings, random streams, array layouts, dtypes, loops, formulas, and floating-point operation order.
compiled state names remain governed by `mrm/sim/state_spec.py`. report suspected bugs separately.

there are 94 Python files. the other 62 files contain configuration, reference prose, or scientific artifacts.
review their role separately. preserve parsed configuration values and keep serialized scientific data byte-identical.
`docs/CODE_STYLE.md` is the detailed guide. the user's preferences in this document take precedence.

## what is the procedure for each file?

1. read the whole file and its relevant callers or tests.
2. make a focused proposal against the frozen input. preserve any newer user edits when integrating it.
3. compile without imports. compare the executable AST, signatures, and literals with the input.
4. inspect every executable difference. allow only reviewed local renames or equivalent readable steps.
5. apply the file, record its result, and move to the next file. run relevant tests at coherent boundaries.

## what is complete?

94 of 94 Python files are reviewed and applied. executable checks pass after accounting for documented
local renames. the per-file list and hashes are in the manifest. completed files by package —

- calibration — 8 of 8 Python files — complete
- control — 22 of 22 Python files — complete
- core — 4 of 4 Python files — complete
- extraction — 7 of 7 Python files — complete
- params — 9 of 9 Python files — complete
- plant — 11 of 11 Python files — complete
- scenarios — 5 of 5 Python files — complete
- sim — 12 of 12 Python files — complete
- top-level — 4 of 4 Python files — complete
- validation — 7 of 7 Python files — complete
- waveform — 5 of 5 Python files — complete

all file reviews are complete. 62 of 62 non-code files are also reviewed.
comments in presets and the target README are clearer. parsed YAML values are unchanged.
all 37 JSON/NPZ artifacts are byte-identical. generated calibrated presets and frozen held-out
files retain their bytes. their role and structure are recorded separately.
newer user edits to the optics introduction found during the final audit are preserved.

## how will unchanged behavior be checked?

six fixed performance scenarios were saved before editing. compare the final signals with
`tools/perf_compare.py` and require zero numerical differences. baseline `mrm golden` matches all three cases.
compare final tests with the baseline, including failures and skips. do not update goldens to hide differences.

the baseline main suite finished — 2,029 passed, 7 failed, 119 skipped, 14 xfailed,
and 1 xpassed. it excluded the Python bridge file and included 12 C bridge cases. failures cover thermal target checks, the tutorial notebook, and generated variable-map records.
the isolated bridge suite now passes all 42 tests in both baseline and edited code. the earlier full run's
signal 13 did not recur in isolation.

focused plant, core, and control checks pass. their individual counts and logs are in the work folder.
parameter checks pass — 180 in the broad run, then both LaTeX checks after retaining the inspected local name.
scenario checks pass — 64 tests. runner block/start/reset checks pass — 16. registry checks pass — 26.
Gym and compiled-policy checks pass — 42. metrics pass — 7. vector recording/replay pass — 22.
reference-engine parity passes — 23. manifest and CLI checks pass — 19.
extraction checks pass — 121 tests. calibration machinery, target schema, and isolation pass — 111.
sensitivity and oracle checks pass — 19. waveform checks pass — 42. material checks pass — 42.
all 94 proposals pass executable AST checks. public interfaces and runtime literals are preserved.
the earlier private `world_summary.a` signature rename was reviewed separately with its caller.
applied hashes match live files after retaining the newer optics prose. no tests or golden files were changed.
all six numerical cases match exactly — 488 signals, zero differences, no missing arrays or shape changes.
all three golden cases match. the final broad suite finished. six documentation checks exposed examples or
file-layout details removed during condensation. the reward examples, nominal oracle range,
sensor/aggressor statement, recorded peak-seeking behavior, command examples, and run-directory names
are restored. all six follow-up checks pass. damaged documentation references now use plain code names.
the broad run recorded 2,013 passed, 13 failed, 117 skipped, 13 xfailed, and 2 xpassed. its six new
documentation failures used the earlier loaded prose. the revised prose passes all six checks in a fresh run.
the other seven failures match the baseline — three thermal targets, the tutorial notebook, and three
variable-map checks. no new failures remain after the focused rerun.

the comparison covers the same 2,158 test identities after excluding 12 C bridge cases from the baseline
main run. both bridge files pass separately — 42 tests in both versions. two previously skipped KaTeX
checks now pass. one machine-load-dependent performance xfail became an xpass. final executable,
signature, literal, configuration, artifact, live-hash, and whitespace checks pass. the review is complete.

## where is the resumable record?

`/tmp/mrm-readability-20261023/` holds the frozen baseline, original hashes, proposals, individual reports,
AST checks, numerical baselines, and test logs. `manifest.json` records which files are applied.
`agent-instructions.md` describes the original proposal boundaries — its delegation instructions are superseded.
update this document and the manifest after each file. do not restart completed work.

possible pre-existing issues are recorded in the thermal FEM and experiment reports.
they are static observations, not verified fixes, and remain outside this pass.

## optics walkthrough follow-up

the reader knows lightmatter-capstone chapters 1–5, the two-direction field balance, port injections,
the implicit field derivative, and segment energy/loss integration. explain the physical problem first,
then its mathematical model, then the code. reuse established concepts and keep verification high-level.

continue in file order. check simulation usage and flag reference-only functions. use one best-supported
physical model as the target for cleanup. do not add physics or change parameter defaults during cleanup.

the retired, user-commented zero-backscatter helper and its dangling alias are removed. `ring_rows_nb`
now uses the existing staged exact solver for both zero and nonzero backscatter. imports work again.
the reciprocal and phase-decomposition helpers have brief clarifying comments and unchanged arithmetic.
the reciprocal and phase-decomposition helpers are covered. the four quarter-turn cases are angle
bookkeeping, not a limit of four resonances. TCMT is covered. the workspace helpers are next.
TCMT denominator names now distinguish detuning from decay. its arithmetic is unchanged, and 16 focused
optics checks pass. the steady-state TCMT kernel and comparison API are now in `archive/optics/tcmt.py`.
production accepts exact optics only. archive comparisons remain tested. bit-rate waveform TCMT remains active.
the cached thermal shortcuts remain to be assessed as the walkthrough reaches them. full consolidation is not complete.

67 optics and engine-adapter checks pass. four bus comparisons cover 3,540 values, with maximum
differences of 1.5e-13 relative to each field's scale for zero backscatter and zero for nonzero backscatter.
eight unit-ring comparisons also pass. the guide source compiles. snapshots and comparison results are
in `/tmp/mrm-optics-cleanup-20261025/`. 12 non-soak golden checks pass. the long soak was not rerun.

## what is the stricter comment pass?

the user requested a follow-up style pass after the completed readability review.
use concise, single-line `#` comments in place of explanatory docstrings.
each line holds a complete statement, with no wrapped prose.
prefer lowercase prose and dashes, while preserving code names, equations, and unit capitalization.
use ASD-STE100 principles and leave learning annotations to the reader.
preserve all existing reader annotations and process files sequentially without subagents.

core physics functions also define actual input and output names as `code_name = physics_symbol (units)`.
use `(1)` for dimensionless quantities and positional return entries for unnamed outputs.
check the equations before assigning units, especially field amplitudes, energies, Hz, and rad/s.
mixed-unit packed arrays refer to their field definitions instead of receiving a single unit.

the frozen input, sequential file manifest, proposals, and checks for this follow-up are in
`/tmp/mrm-comment-style-20261023/`. the prior readability baseline remains separate.
the follow-up is complete - 94 of 94 Python files are applied and checked.
2,859 explanatory docstrings now use source comments. runtime strings remain strings.
38 core physics functions define their actual input and output names, equation symbols, and units.
the existing reader annotations, including newer optics edits made during the pass, are preserved.

all 94 files compile and pass executable AST comparison. the reviewed executable differences preserve
nine CLI help strings as explicit literals and let scenario descriptions read source comments.
four existing test files now read comments instead of docstrings, with their numerical assertions retained.
literal code examples retain their syntax. prose uses dashes, and wrapped comment fragments are joined.

verification passed - 164 initial integration checks, 357 physics checks, and 80 scenario, CLI, and
documentation checks. the final eight comment contracts also pass after the wording review.
the physics checks cover optics, phase, implicit self-heating, thermal states, electrical behavior,
sensing, materials, optical waveforms, and compiled/reference engine parity.
the XML reports and per-file AST, annotation, CLI-help, and hash checks are in the follow-up work folder.

## what did the scatterer-helper follow-up correct?

the unit definitions above covered 38 selected functions, rather than every physics helper.
on 2026-10-25, the user identified missing definitions in `_interpolated_scatterer_amplitude`.
its comments now define both inputs, both returned names, their equation symbols, and their units.
they also define the per-order reflection mapping and interpolation weights.
the style guide explicitly includes private physics helpers. existing reader annotations are preserved.
the executable AST is unchanged, and all five focused optics checks pass.

## how was the remaining optics coverage checked?

the `_exact_line` omission exposed incomplete coverage after the single-helper correction.
the follow-up now inventories all 75 functions in `mrm/plant/optics.py`, including private helpers and methods.
every signature parameter has a name, symbol or role, and units or a typed field-layout reference.
every return value and modified output buffer has its units or field layout defined.
generic numerical helpers preserve caller units, and packed arrays identify their mixed-unit fields.
normalized power fractions, stored energy per input watt, absolute powers, and phase slopes are distinguished.

the signature-based coverage check passes for all 75 functions. all 53 optics tests pass.
the executable AST, function-body comments, and reader markers match the start of this follow-up.
the detailed inventory, contracts, snapshots, and checks are recorded in the work folder named by
`/tmp/mrm-optics-unit-audit-workdir`.
the style guide now requires a signature inventory before a pass is reported complete.

## steady-state TCMT archive - 25 october 2026

`archive/optics/tcmt.py` retains the unchanged TCMT kernel, derivatives, and comparison API.
production accepts exact optics only and rejects stale TCMT requests.
legacy config keys and compiled slots remain to preserve saved layouts.
the waveform time-domain model and energy-decay conversions remain active.
the guide and variable-map descriptions now distinguish these uses.
the next walkthrough section is the workspace helpers.

verification - 186 Python checks and 13 variable-map checks pass after correcting one edited test fixture.
this includes all 12 non-soak golden checks. the long soak was not rerun.
four bus comparisons cover 3,540 values and match the pre-archive snapshot exactly.
eight ring-row comparisons pass. the archived kernel and exact field-solver ASTs are unchanged.
the guide compiles, and generated source links and mathematical notation pass their checks.
one singular-ring test fails on both the pre-archive snapshot and the final code.
`test_degenerate_row_raises_on_both_paths` expects the general adapter to reject a perfectly lossless,
uncoupled ring at resonance. the general adapter does not raise the expected error.
this separate edge case was not changed during the archive work.
snapshots, numerical comparisons, and test logs are in `/tmp/mrm-tcmt-archive-20261025/`.

## physical quantity naming - 25 october 2026

follow the quantity through its defining expression before choosing its name.
separate field coefficients, power fractions, attenuation exponents, rates, and derivatives.
use derivative names that identify the numerator and the differentiation variable.
keep public keyword arguments, saved keys, packed layouts, and the reader's annotations.
work sequentially and record each reviewed rename by function.
verify each change by reversing only the identifier mapping and comparing executable ASTs.
then run the affected physics and engine checks.

work folder - the path in `/tmp/mrm-quantity-names-workdir`.
status - quantity names updated in 19 files, including optics, thermal, electrical, sensing, waveform, and control calculations.
the same physical quantities use consistent names in the scalar, staged, cached, and reference paths.
right-hand-side entries use `cw_derivative_rhs` and `ccw_derivative_rhs`.
the squared reflection coefficient uses `scatterer_reflectance`.
absorbed shares of intrinsic loss remain distinct from absorbed power fractions of the optical input.
public keyword arguments, saved keys, and packed layouts are preserved.
all 94 Python files compile and match their starting executable AST after undoing only identifier renames.
all 75 optics function contracts match their argument names.
reader annotations remain intact, and generated comments use the new identifiers.
verification complete - the broad physics, engine, extraction, parameter, and controller run passed 710 tests with 4 expected failures.
the focused final-revision run passed 104 tests with 1 expected failures.
source hashes match the checked files. no numerical equations, operation order, or runtime literals changed.
the naming rules and representative quantities are in [physical quantity names](../../docs/QUANTITY_NAMES.md).

## workspace walkthrough - 25 october 2026

the workspace constants, make_workspace, and make_bus_outputs are covered.
cw means complex workspace and includes both propagation directions.
res stores the unit-input response. the two real result blocks hold binary data levels, not thermal branches.
_ring_has_backscatter and its compatibility alias have no callers in the current repository.
skip this unused helper in the walkthrough.
the COMPLEX_WORKSPACE_ROW_SCATTERER_FIELD_REFLECTION_COEFFICIENT comment now identifies a complex field amplitude rather than a power reflectance.
this comment edit preserves the executable AST.
continue at _exact_stages - derive its closed-form loop solve from the established two-direction balance.

## walkthrough pacing - 26 october 2026

skip a function when it only optimizes calculations already explained.
state the equivalent implementation and confirm whether any approximation is introduced.
continue to explain new physical assumptions, approximations, and numerical methods.
_exact_stages and _exact_stages_slope rearrange the established exact field and derivative calculations.
ring_rows_nb prepares those same quantities and has no new physics.
evaluate_ring_optical_outputs connects the unit response to actual input power, binary data averages, monitor power, and heat.
its phase-to-wavelength derivative uses the chain rule with input power and optical parameters held fixed.
dpabs_dlambda_res_nb repeats that absorbed-power and slope calculation without writing all outputs.
next new topic - the bounds used by the implicit thermal solver, starting at pabs_bounds_nb.
leave the user's parallel source readability changes untouched.

## optics storage names and layout - 26 october 2026

prefer explicit names over abbreviated field codes.
row, header, cache, and view names now state their storage role and the quantity stored there.
all 204 storage assignments in optics.py are grouped after imports and before the first function.
this includes output layouts, normalized responses, workspaces, packed headers, shared views, and caches.
`_as_unsigned_array_index` retains the original unsigned 64-bit cast.
all row positions, counts, array shapes, dtypes, and numerical expressions are preserved.
public view-field strings and recorded signal names are preserved.
references in code, tests, tools, and readable source descriptions use the explicit names.

work folder - the path in `/tmp/mrm-optics-row-names-workdir`.
the inverse AST check covers 203 renamed identifiers in 23 Python files.
it separately preserves a concurrent removal of the unused `_ring_has_backscatter` helper and its old alias.
reader annotations are preserved, including new annotations added during the pass.
verification complete - 233 focused tests passed, one expected failure remained, and one error-path test failed.
`test_degenerate_row_raises_on_both_paths` fails at the same assertion in an isolated copy of the starting source.
the focused run therefore has no new failures from the storage pass.
all workspace and output shapes, row counts, and dtypes match the original layout.
the source index was refreshed for the moved declarations and the explicit identifiers.

## optics type contracts - 26 october 2026

all 72 authored functions, including properties and the workspace validator, declare each parameter and return type.
input/output comments give the type, dtype, dimensions, physical symbol, and units.
parameters, returned tuple items, tuple type positions, and input/output comments use separate lines.
array aliases identify precision and rank. workspace aliases add their capacity contract.
the binary-data dictionary and both response records have explicit field types.

the staged ring solvers and ring_rows_nb validate workspace dtype, dimensions, and capacity before access.
larger buffers and strided views remain valid. no eager numba signatures or new dependencies were added.
the calculation bodies, defaults, argument order, and reader annotations match the starting source after removing only annotations and the new validation calls.

work folder - the path in `/tmp/mrm-optics-types-workdir`.
the 20 contract checks pass with JIT enabled and with JIT disabled.
the focused integration run passes 191 tests with one expected failure and the previously reproduced lossless-ring exception failure.
no new numerical failures were found.
benchmarks remain about 4.6 us for one level, 8.4 us for two levels, and 13.5 us with phase derivatives.
see [optics input and output types](OPTICS_TYPES.md) for the data layouts and validation boundary.

## optics comment placement - 27 october 2026

all 72 authored functions place each description on the same line as its parameter or returned type.
direction prefixes are removed. names, symbols, units, meanings, and type descriptions retain their wording.
tuple return annotations show each position separately. shared array aliases remain available.
493 identical repeated return comments above selfheat_views are reduced to one description per position.
the source index reads the signature comments and retains support for existing header comments elsewhere.

the executable AST and resolved type hints match the frozen source.
all descriptions and other comments, including user reading notes, are preserved.
the per-function manifest, snapshot, and checks are in the folder named by /tmp/mrm-optics-inline-contracts-workdir.

## teaching precision - 27 october 2026

start with the concrete question, physical situation, and purpose before introducing technical shorthand.
explain exactly what a bound permits the solver to do and what a failing bound means.
distinguish disabled physical effects, uncertain physical parameters, and approximate numerical safeguards.
never imply that backscatter-inclusive code means the current preset enables backscatter.
state finite numerical test coverage separately from a general mathematical guarantee.
explain line shapes in words before naming them or giving their equations.
the reader prioritizes understanding the accuracy tradeoff over hearing an optimization rationale.

## slope-bound walkthrough - 27 october 2026

pabs_bounds_nb is covered - peak power and curvature, including the tested backscatter limits.
pabs_slope_bound_nb finds the largest absolute Airy loss slope and adds a 10 percent margin.
explain the curve first, then its slope, the maximum-slope location, and each corresponding code block.
relate the temperature-slope bound to lagged cross-ring heat flow, separately from forward optical propagation.
the startup cross-ring gain check uses a separate Lorentzian estimate in realize._selfheat_lag_gain.
do not claim that this specific helper directly supplies that startup check.
next function - bus_finalize_nb and its forward-output and returned-reflection helpers.

## bus output walkthrough - 27 october 2026

bus_finalize_nb delegates to independent forward-output and returned-reflection calculations.
_bus_pout_nb is covered - conditional zero/one powers at the final bus output, downstream transmission, and mean bus power.
the reverse loop accumulates forward attenuation and is not a backward optical field solve.
conditional powers freeze the current thermal state while selecting one ring's voltage level.
independent data allows products of mean transfers to give the exact average within the single-pass model.
existing tests enumerate all two-ring binary combinations and check conditional outputs.
next function - _bus_refl_nb, including the two-crossing average and limits from omitted repeated reflections.

## returned-power walkthrough - 27 october 2026

_bus_refl_nb returned_power_w is covered through the saved returned-reflection output.
explain two crossings using power transmission fractions and average their square under the same-data-state assumption.
the original laser power and per-ring reflection fractions combine with a round-trip attenuation product.
waveguide segments enter twice. upstream rings enter through their averaged squared power transmission.
the implementation reconstructs this moment from the saved mean, zero-level, and one-level powers.
returned powers add without inter-ring field interference or repeated inter-ring reflections.
the same upstream data state on both crossings is a modeling assumption and not guaranteed at 50 Gb/s.
next - the final reflection_pair_sum and FORWARD_POWER_RELATIVE_ERROR_BOUND assignments in _bus_refl_nb.

## ring output function name - 27 october 2026

ring_lines_nb is now evaluate_ring_optical_outputs. all active call sites use the descriptive name.
the previous name remains an alias to the same compiled function.
the comments explain the response per input watt, binary data averages, actual powers, and totals across wavelengths.
the executable AST matches the frozen source after normalizing only the rename and alias.
the snapshot and change checks are in the folder named by /tmp/mrm-ring-optical-outputs-workdir.

## repeated-reflection estimate - 27 october 2026

_bus_refl_nb is covered through the final pair-sum and forward-power error estimate.
start from an extra forward-going path with two reflections, then derive the two-ring geometric field sum.
explain field reflection magnitudes versus reflected power fractions before forming pair products.
the all-pairs identity avoids listing each pair explicitly.
NRZ uses RMS reflection amplitudes and is a leading-order data-averaged estimate, not a universal data-pattern guarantee.
the reported estimate does not correct the optical outputs.
p1 is encoded in the saved mean power and is not an argument to _bus_refl_nb.
explain mathematics and its purpose before mapping expressions to code.
next function - bus_propagate_nb, which orchestrates the previously covered forward ring walk.

## variables and adapter walkthrough - 27 october 2026

define every symbol before its first use, with meaning and units.
numerical examples must trace quantities from model inputs or solved outputs through the reported result.
reflection power fractions come from solved reflected power divided by local arriving power.
bus_propagate_nb only orchestrates the already-covered forward walk and finalization.
skip its implementation and the packed-array view helpers, which add no physics.
_set_trial_temperature_phase is covered - reference temperature, quadratic shift, local phase conversion, and returned tuning slope.
its initial-ring power reset restarts the bus sweep; later inputs come from upstream commits.
next substantive function - absorbed_power_at_trial_temperature.

## trial heating and commit walkthrough - 28 october 2026

absorbed_power_at_trial_temperature is covered - update phases at a proposed endpoint temperature, evaluate absorbed power and resonance sensitivity, then convert that sensitivity to W/K.
its cached zero-backscatter branch is an equivalent calculation for zero coefficients and can be skipped as implementation optimization.
trial evaluation may modify working storage but does not advance physical time or accept the thermal endpoint.
commit_optics_at_solved_temperature saves the chosen ring outputs, forwards power through the next bus segment, and finalizes the last ring.
the derivative is used to improve temperature guesses and does not propagate heat.
next - selfheat_bounds and its phase-to-temperature bound conversion, skipping repeated bounds implementations.

## phase-to-temperature bound conversion - 28 october 2026

selfheat_bounds and the equivalent selfheat_bounds_general/sh_bounds conversion are covered.
dt_max_k is a temperature excursion in K, not a time step.
bound inputs retain all laser power through upstream rings and account for waveguide losses, within the single-pass model.
explain maximum phase sensitivity across lines and maximum tuning slope over the stated temperature interval.
temperature curvature has two contributions - bending of optical absorption with phase and bending of phase with temperature.
the reference general trial/commit helpers repeat prior calculations and are used for verification. skip their bodies.
following cache, rotation, and workspace routines should be skipped when they only optimize established equations.
flag the optional far-line hold separately because it introduces a real linear-response approximation.

## mathematical exposition and rendering - 28 october 2026

the user prefers explicit mathematical derivations over omitted chain-rule or inequality steps.
this supersedes the earlier preference to avoid expanding derivatives when the expansion explains the calculation.
use the order - purpose, variable definitions and units, assumptions, derivation, bound, numerical example, code mapping, accuracy limits.
define each symbol before its first equation and distinguish resonance wavelength from laser wavelength.
state which quantities remain fixed and which temperature interval a bound covers.
show the chain rule, absolute values, and bound substitutions before stating the final bound.
use simple standalone LaTeX displays and short aligned calculations.
avoid long underbraces, embedded prose labels, crowded displays, and unnecessarily large delimiters.
for multiple laser lines, retain per-line phase dependence where needed instead of implying one common phase with identical conversion.

## far-line hold - 28 october 2026

skip pure cache and phase-rotation implementations; the far-line hold is a genuine approximation and must be explained.
it is off by default and is implemented only on the zero-backscatter path.
_far_hold_entry checks the Airy denominator at both data levels, requiring at least 65 times its resonant minimum.
it caches response values and phase/amplitude partial derivatives at a hold point.
held evaluations use first-order Taylor response in phase and round-trip field transmission.
round-trip group delay scales normalized stored energy separately; incoming power and absorbed-loss shares are applied at current values.
reference phase drift and trial rotation are each limited to 5e-4 rad; amplitude drift is limited to 3e-5.
coupler changes or drift invalidate the cached point. excessive trial rotation disables hold and uses the full response.
worked single-level loss example uses t1=.95, t2=.99, a=.98, phi=1 rad, dphi=3e-4 rad, da=1e-5.
linear loss=0.004474315308764865; exact loss=0.0044743176361430655.
at 2 mW input and heat fraction .8, absorbed-power error is about 3.7 pW for this example only.
validation scope is separate from universal guarantees. the default stays off for accuracy-first work.
next - identify any remaining new concepts in response reuse and bound updates, then finish public wrappers without repeating known calculations.

## cache function names - 28 october 2026

cache-management functions now start with cache_.
the names cover coupler and loss factors, Airy refresh, saved response reads, output writes, matching, invalidation, and engine wavelength keys.
concurrent optics consolidation moved most helpers to archive/optics/retired_cached_approximations.py and removed the engine cache-refresh wrapper.
the archived implementation retains the new names and previous aliases. remaining production cache helpers retain the prefix.
cache reuse retains the equations. the optional far-line approximation remains separately identified.
the archived optics AST matches the frozen source after normalizing the function names and aliases.
the name manifest, snapshots, location inventory, and checks are in the folder named by /tmp/mrm-cache-function-names-workdir.

## one production optical path - 28 october 2026

the latest user direction supersedes the earlier plan to retain a separate exact Airy cache path.
every ring now uses the general two-direction field solver, including zero backscatter.
retired Airy caches, polynomial rotation, and far-line hold are preserved in
`archive/optics/retired_cached_approximations.py` solely for explicit numerical reference comparisons.
production does not import the archive.
Plant optics_far_hold, pack_selfheat_args far_hold, and ReferenceEngine airy selectors are removed.
the runner rejects a stale optics_far_hold option, and low-level stale far-line headers fail explicitly.
physical backscatter parameters and defaults are unchanged.
exact reuse of an identical final trial remains; it does not choose another model or approximation.
retired packed-layout slots remain reserved for compatibility.
all actual field, derivative, optical-output, and bound equations retain their executable ASTs.
a zero complex determinant now raises an explicit singular-field error.
136 Python checks and 13 variable-map checks pass, including all 12 non-soak goldens.
one existing expected failure remains, and two long-soak cases were not run.
1,800 numerical comparison values pass. nonzero-backscatter comparisons match exactly;
zero-backscatter absorbed-power differences stay below 1.9e-16 W.
two golden records changed only at rounding level and are documented in docs/CHANGELOG.md.
a warmed one-ring, eight-line NRZ heating call takes about 0.25 us in the archived specialization
and 1.70 us in the general path. this is an inner-call measurement, not a whole-run timing.
see archive/docs/OPTICS_CONSOLIDATION.md and /tmp/mrm-optics-shortcut-retirement-20261028/validation.json.
the next walkthrough can skip the retired optimization helpers entirely.

## remaining optics interfaces - 28 october 2026

finish the file in code order after selfheat_bounds_general.
pass_through_power_to_next_ring repeats the established bus handoff and finalization.
cache match and clear only manage exact final-trial reuse.
pack_selfheat_args prepares float values and integer offsets, validates and broadcasts inputs, initializes reference parameters, and reserves outputs and workspaces.
its phase sensitivity uses the supplied laser wavelength and group delay. it does not solve temperature or advance time.
_evaluate_ring_input_array and _evaluate_ring_response wrap the established differentiated field solve.
RingResponse stores complex port fields, directional energies, intrinsic loss, and power derivatives.
BusResult stores powers rather than complex port fields. intrinsic loss and absorbed heating remain distinct.
ring_exact is a public single-ring interface used by validation replicas and tests, rather than the compiled thermal inner loop.
ring_scattering_matrix has no simulation caller, including through ring_smatrix. skip its body under the user's rule.
bus_propagate is used by the controller model and wraps the established bus calculation.
absorbed_power_and_resonance_slope has no simulation caller, including through dpabs_dlambda_res. skip its repeated body.
validation helpers and compatibility aliases introduce no physical model.
the optics.py physical calculations have now been covered. the next new topic is the safeguarded temperature root search in selfheat.py.

## phase walkthrough begins - 28 october 2026

start phase.py in code order after completing optics.py.
covered module purpose, imports, RP_* storage indices, PhaseParams and its setup methods, and bus_t2_from_plant_params.
PhaseParams prepares fixed parameters and voltage tables. it does not advance state.
reference resonance and intrinsic loss already include the junction at reference bias.
explain ring-level junction index and free-carrier loss differences relative to that bias before describing cached reference values.
distinguish table per-length quantities from ring-level outputs. defer their electrical derivations to electrical.py.
B counts simulated worlds, N rings, and G voltage-grid points. array dimensions are software layout.
bus attenuation follows dP/dz = -alpha_bus P and gives power transmission exp(-alpha_bus d).
this is a power fraction, not a field amplitude fraction.
the first segment is unity because input loss is handled upstream. downstream segments share the supplied spacing. the final segment is unity here.
existing reference-state checks verify zero shift, resonance phase, field attenuation, absorbed fraction, coupling, and FSR. no new tests were run for this explanation.
next function - thermal_shift_m, followed by local_thermo_optic. derive the integral with distinct T_ref and T_0 before mapping to code.

## equation-free visual atlas - 28 october 2026

read EXCALIDRAW.md and the new supplied clipboard drawing before creating the atlas.
preserve the supplied drawing unchanged as 00-ring-model-reference.excalidraw.
add 25 native editable diagrams covering the physical concepts discussed in this chat.
use Excalidraw font family 5 at size 36, dark sketch strokes, and spacious transparent shapes.
add no mathematical equations. label geometry, directions, graphs, and calculation flows in plain language.
keep physical schematics separate from solver and control-flow drawings.
provide individual native files, a combined atlas with 26 named frames, SVG/PNG previews, and an offline gallery.
the atlas is in docs/diagrams/optics and the layout generator is tools/build_excalidraw_atlas.py.
export previews through the official Excalidraw renderer with the reference font loaded.
inspect rendered layouts and check text bounds for collisions.
check all 26 gallery selections, local-file image loading, editable-file targets, enlargement, and mobile overflow.
curves remain schematic. illustrative measurement dots are not experimental data.
no production simulation code changed for this request.

## equation-only visual companion - 28 october 2026

create docs/diagrams/optics-math as a separate companion to the labelled concept drawings.
use short topic labels, rendered LaTeX equations, and symbol definitions with units.
include no explanatory paragraphs on the equation sheets.
cover topics 00 through 25 and add 17a for phase envelopes.
keep the full ring model, zero-backscatter limit, scalar thermal illustration, Lorentzian study model, and archived TCMT labelled separately.
include the finite-step gain, safeguarded trial candidates, held-power solution, linear input ramp, phase-to-temperature bounds, and statistical link model.
render 127 expressions on 27 sheets with MathJax. KaTeX also accepts every expression.
store vector SVG equation images in Excalidraw and preserve their LaTeX in customData, source.json, equations.tex, and individual latex files.
provide individual native sheets, a combined atlas, SVG/PNG previews, and an offline gallery.
check image assets, native frame contents, label and equation overlap, gallery navigation, and local-file loading.
no simulation code changed. creating equation sheets does not establish that the user has understood the next root-solver lesson.

## thermal tuning law and rebasing - 29 october 2026

covered calculate_thermal_resonance_shift_m and rebase_thermal_tuning_coefficients.
these retain thermal_shift_m and local_thermo_optic as aliases after the user's readability renames.
explain the temperature-to-resonance map with bias fixed before introducing code.
T_ref anchors the known resonance. T_0 anchors the specified tuning slope. neither is necessarily ambient or the previous temperature.
define s(T) = d lambda_r/dT and derive the linear-in-temperature slope model and its integrated quadratic shift.
use the integral between T_ref and T, retaining the lower-limit term.
illustrative example - T_0=300 K, T_ref=310 K, T=330 K, s_0=75 pm/K, beta=.001/K gives 1530 pm shift.
rebasing is exact algebra within the quadratic model, not a linear-only approximation or a time integration step.
at T_prev=330 K, s_local=77.25 pm/K and beta_local=.001/1.03 per K. a 2 K increment gives 154.65 pm, including .15 pm curvature contribution.
derive s_local*beta_local = s_0*beta to show curvature is retained.
engine uses the previous ring temperature as the trial-phase reference and passes these rebased coefficients to the optical adapter.
state the fitted-law limitation and the nonzero denominator assumption for rebasing.
existing phase test checks rebased shift differences and finite-difference slope. no tests rerun for this explanation.
next - evaluate_ring_resonance_shifts and its workspace equivalent. explain the voltage contribution and junction lookup before mapping code. skip only duplicate allocation wrapper mechanics.

## optics, phase, and thermal style - 29 october 2026

completed the optics audit fixes and applied the same style to phase.py and thermal.py sequentially.
all 151 authored functions and methods have typed same-line physical contracts, including nested helpers.
function names, workspace names, and phase column names state their physical role. prior API names remain aliases.
record fields, configuration keys, numeric layouts, arithmetic, defaults, and loop order remain unchanged.
comments use short lowercase statements with dashes. existing reader annotations remain intact.
detailed thermal equations and assumptions are retained in archive/docs/THERMAL_IMPLEMENTATION_NOTES.md.
the normalized calculation AST matches the starting source in all three files.
272 physics checks pass with one expected failure and the separately reproduced legacy TCMT-requesting phase failure.
seven engine and self-heating integration checks pass.
see archive/docs/PHYSICS_READABILITY.md for the complete function inventory.
work folder - the path in /tmp/mrm-physics-readability-workdir.

## voltage-induced resonance shift - 29 october 2026

covered evaluate_ring_resonance_shifts and evaluate_ring_resonance_shifts_with_workspace.
explain reverse-bias depletion, junction table lookup, ring-length averaging, resonance condition, and additive shift before code.
use q(V) for the junction table's dimensionless index change, f for junction fill fraction, and n_J(V)=f*q(V) for its ring average.
linear interpolation uses voltage-position weight between table neighbors. out-of-range voltages hold endpoint values and set a flag.
derive the first-order voltage wavelength shift from n_eff(lambda)*L=m*lambda with length fixed and n_g=n_eff-lambda*d n_eff/d lambda.
Delta_lambda_V=(lambda_ref/n_g)*(n_J(V)-n_J(V_ref)). group index includes wavelength dispersion.
helper also returns ring-averaged junction loss f*alpha_J, capacitance f*L*c_j, and resistance r_s/(f*L). define table units first and explain extensive versus parallel scaling.
zero junction length produces infinite series resistance in the implementation.
illustrative full voltage chain - q(0 V)=0, q(2 V)=4e-4, interpolate at 1 V, f=.5, V_ref=0 V, lambda_ref=1310 nm, n_g=4. wavelength shift is 32.75 pm.
combined with the prior illustrative thermal shift of 1530 pm, total shift is 1562.75 pm.
workspace wrapper differs only by allocation. body looks up junction values, loops over rings, obtains thermal shift, adds voltage shift, and writes outputs in place.
this helper evaluates one bias vector; the later binary wrapper calls it for both levels.
accuracy limits - piecewise-linear voltage tables, endpoint holding, fixed reference group index in the first-order index-to-wavelength conversion, and additive thermal/electrical shifts.
existing test checks configured near-zero voltage efficiency and directions of resonance shift, attenuation, and capacitance change. no new tests run.
next function - calculate_intrinsic_loss_temperature_factor, followed by write_ring_optical_inputs_for_data_level.

## temperature-dependent optical loss - 29 october 2026

covered calculate_intrinsic_loss_temperature_factor and the loss-budget portion of write_ring_optical_inputs_for_data_level before its laser-line loop.
distinguish thermal movement of resonance from thermal changes in intrinsic attenuation and notch shape.
derive the exponential multiplier from constant fractional loss sensitivities at fixed bias, using log(alpha/alpha_V) rather than a logarithm of a dimensional quantity.
ring temperature and heater-resistor temperature are distinct modeled observers, with separate empirical coefficients and one reference temperature.
base g26.yaml currently specifies both coefficients as zero. illustrative nonzero examples must not be presented as default device behavior.
combine reference intrinsic loss plus the junction loss difference, multiply by the temperature factor, and clamp negative total loss.
derive round-trip field retention as the square root of power retention, exp(-alpha*L/2).
nonabsorptive coefficient stays fixed. absorbed coefficient is max(alpha-alpha_nonheat,0). eta is the absorbed share of intrinsic loss, not the absorbed fraction of bus input.
explain zero-total-loss eta=0 and the upper eta clamp.
example - alpha_ref=100/m, junction current/reference=50/m and 40/m, ring/heater rises=20/40 K, coefficients=.002/.001 per K. factor=exp(.08), alpha=119.161577/m. L=100 um gives a=.994059635. nonheat=30/m gives eta=.748240996.
coefficient interpretation and fixed nonabsorptive loss are compact-model assumptions. constant slopes do not prove temperature dependence of the actual device.
reference-state test checks configured attenuation and heat fraction at the baseline. no tests run for this explanation.
next - the laser-line loop of write_ring_optical_inputs_for_data_level. derive the shifted cold wavelength coordinate, dispersion expansion, optical phase, and group delay before mapping code.

## complete eight-ring overview - 29 october 2026

create docs/diagrams/eight-ring-system as one detailed native Excalidraw drawing.
show eight rings on one shared optical bus, independent NRZ drives, heater DACs and supply limits, drop photodiodes, AFE/ADC channels, and the PI heater loop.
include thermal memory, neighbouring heat paths, aggressor and ambient sources, the die sensor, the receiver model, and diagnostics.
route the die sensor and receiver metrics to diagnostics rather than implying the nominal PI consumes them.
label the 70% peak fraction as a hyperparameter.
use eight consistent laser colors across laser teeth, ring identities, and receiver lanes after the user's color request.
use slate electrical paths and amber thermal paths. keep labels dark and keep the reference's handwritten appearance.
use a ring-detail inset and short labels. add no equations or description blocks.
check all eight electrical/readout lanes, matched colors, native editability, text overlaps, and paths crossing labels.
provide a full SVG/PNG export and an offline pan/zoom viewer with section presets.
no production simulation code changed.

## shifted cold phase curve and dispersion - 29 october 2026

covered the remaining laser-line loop in write_ring_optical_inputs_for_data_level.
define the cold curve as the reference-state curve, not necessarily room temperature.
model translates that phase curve by the total resonance shift. x=lambda_laser-shift is a reference-curve coordinate, not a changed physical laser wavelength.
d=x-lambda_ref measures distance along the reference curve. at laser=lambda_ref+shift, x=lambda_ref and phase=2*pi*m by construction.
derive effective-index Taylor coefficients from n_g=n-lambda*n_prime and n_g_prime=-lambda*n_second.
index model is quadratic in d. coefficients are n_prime=(n0-ng0)/lambda_ref and n_second=-D/lambda_ref, where D is reference group-index wavelength derivative.
phase is 2*pi*n(x)*L/x, with no additional coupler phase because the reference phase already incorporates it.
group delay is the slope of propagation phase with angular frequency. use the first-order group-index expansion ng0+D*d, times L/c.
phase uses a second-order effective-index expansion, while group delay retains first-order group-index dispersion. the latter is not the exact derivative of that finite polynomial away from reference.
example - lambda_ref=1310 nm, n0=2.4, ng0=4.2, D=.001 per nm, longitudinal order100 gives L=54.583333 um. laser1311.5 nm and shift1 nm give x1310.5 nm, d.5 nm, n2.399312882, phase627.89898746 rad, residual-.41954326 rad from2*pi*100, delay.76478672 ps. shift1.5 nm puts this laser exactly at the modeled resonance.
loop copies the previously covered amplitude retention and heat fraction to each line and writes delay only when requested.
accuracy discussion distinguishes exact resonance placement within the translated model from independent physical accuracy.
rigid translation misses temperature-dependent changes of resonance spacing. documented solver-table comparison gives about33 pm adjacent-order and66 pm second-order discrepancy for the stated g26 7.6 nm case.
existing phase tests check moved resonance, baseline delay, FSR, and comparison with the fuller extracted-index calculation. no tests rerun for this explanation.
next - evaluate_binary_ring_optical_inputs and its workspace body. skip duplicated allocation mechanics and connect zero/one outputs to already-covered bit averaging. then evaluate_coupler_power_fractions, which introduces the wavelength-dependent coupling law.

## binary inputs and coupler dispersion - 2 november 2026

finished phase.py in code order.
evaluate_binary_ring_optical_inputs is an allocation wrapper. its workspace body repeats established junction, thermal-shift, and per-line optics-input calculations for V0 and V1 at shared instantaneous temperatures.
save resonance shift, capacitance, and series resistance for both levels. output flags retain clipping from either level.
the common intrinsic-loss temperature multiplier is evaluated once and reused exactly because its inputs are the same.
only the level-zero round-trip delay is stored and used for both levels. this is a separate approximation when dispersion and distinct resonance shifts would give distinct delays.
no bit weighting or field solve happens here. optics.py performs those downstream, as already covered.
evaluate_coupler_power_fractions introduces the last new law - constant logarithmic coupling sensitivity versus actual laser wavelength, separately for through and drop couplers.
define K_j^2 as cross-coupled power fraction at a coupler, not the final through-port transmission of the complete ring.
K_j^2(lambda)=K_j,ref^2*exp(gamma_j*(lambda-lambda_ref)), where gamma_j=d ln(K_j^2)/d lambda and has units 1/m.
reference to the prior fractional-temperature-sensitivity derivation avoids repeating it. integrate logarithmic ratio once to justify the wavelength law.
use actual laser wavelength rather than the shifted reference coordinate used by phase. within this model, heating a ring does not change its coupler fractions at fixed laser wavelength.
illustrative values lambda_ref1310 nm, lambda1315 nm, coupling_ref.1 and gamma.014/nm give coupling.107250818.
loop writes fractions for each ring and line, with values >=1 clamped to1-1e-15.
accuracy limits - local constant logarithmic wavelength slope, no direct temperature/bias coupling dependence, and common delay at level zero. saturation guard does not validate extrapolation.
evaluate_ring_optical_inputs calls the binary input stage and the coupling stage. remaining names are aliases, not other models.
existing split-interface test checks that the combined interface equals the separate calls. optical per-line test checks isolation of line coupling changes. extraction tests inspect coupling artefact passivity and trends. no tests rerun for this explanation.
next file in agreed order - thermal.py. begin with heat storage, source-to-observer paths, and thermal states without repeating the already established temperature-to-optics laws.

## delay and coupling intuition clarification - 2 november 2026

pause forward reading to clarify shared delay and exponential coupling.
explain level-zero delay as a common propagation-time parameter for both voltage cases. separate phase/loss calculations remain intact.
within the translated phase model the two voltage shifts sample different points on the reference group-index curve. this need not give equal delays. no magnitude or hardware-error claim without a calculation.
for coupling exposition, use C(lambda)=K^2 for one coupler to remove the unnecessary j index until the idea is understood.
start from local field overlap and a fractional change per wavelength increment, then dC/dlambda=gamma*C.
explain exponential as the limit of multiplying small fractional changes, before identifying d ln C/dlambda=gamma.
logarithm rewrites fractional sensitivity; it does not introduce a separate physical mechanism.
clarify with one-port excitation that coupler cross-transfer fraction differs from full-ring through-port power because the latter includes the returning ring field and interference.
constant fractional wavelength sensitivity is a compact fit, not a universal directional-coupler law. preserve the actual laser wavelength versus shifted reference-coordinate distinction.
no production code changed and no tests run.

## coupling model foundations and textbook connection - 2 november 2026

user needs physical justification of the exponential wavelength model, not only its consequence under an assumed constant fractional slope.
use lightmatter-capstone chapters3 and4 as the starting point. inspected Ch04.tsx coupled-mode derivation and CouplerWidget.tsx, plus mrm/extraction/coupling.py and coupling_rib160.json.
separate three dependencies - evanescent field versus transverse distance, coherent power exchange versus propagation distance, and final power fraction versus wavelength at fixed geometry.
use sigma for evanescent spatial decay to avoid conflating textbook gamma with the simulator's logarithmic wavelength slope.
the ideal uniform phase-matched lossless coupler gives C=sin^2(kappa_c*ell). derive from the two amplitude equations and initial one-guide launch, referencing textbook equations4.10/4.11.
weak coupling gives C approximately (kappa_c*ell)^2; a gap-overlap approximation kappa_c approximately A(lambda)*exp(-sigma(lambda)*g) connects the Chapter3 tail to wavelength sensitivity. this does not imply an exact exponential versus wavelength.
state that stronger tails at longer wavelength explain the increasing trend only in the illustrated regime; phase mismatch, material dispersion, geometry, and coherent exchange can change it.
exponential runtime law comes from a first-order Taylor expansion of log C around the reference wavelength, gamma=C_prime/C at that point. exponentiation preserves positive C and matches value and first derivative, but is a local approximation and is not uniquely required by physics.
offline extraction computes mode-overlap coupling at nearby wavelengths and saves a central finite difference of log C; runtime reads reference value and slope.
saved rib160 through-coupler example - C0=.104496899 at1310nm, gamma=.00766997928/nm. runtime exponential at1315nm gives .108582179. values refer to saved extraction, not every realized device.
fuller geometry extraction remains distinct from the ideal straight-coupler teaching formula. half-step derivative agreement is numerical support, not validation of geometry or a global exponential fit.
no simulation code changed. phase.py remains covered. pause before thermal.py until this clarification is understood.

## phase.py equation-free visual companion - 2 november 2026

read EXCALIDRAW.md and the supplied clipboard before authoring.
created docs/diagrams/phase with17 new topic drawings and the unchanged39-element ring reference.
all new labels use Excalifont, family5, size36, with dark sketch strokes and transparent shapes.
covered reference state, bus attenuation, thermal tuning and rebasing, junction depletion and tables, combined shifts, loss/heat budget, shifted phase curve, dispersion, shared level-zero delay, two data levels, evanescent overlap, coherent power exchange, local wavelength coupling fit, rigid-comb limitation, and the full input handoff.
physical diagrams and the final calculation-flow board remain separate. no equations were added.
function mapping and assumptions are recorded in the gallery and README rather than crowded into the physical artwork.
individual native files, a combined18-frame Excalidraw atlas, embedded-font SVGs, PNGs, and an offline gallery are complete.
tools/build_phase_diagrams.py rebuilds layouts from the preserved reference. tools/render_excalidraw_atlas.mjs exports with the official Excalidraw package and explicitly loaded font.
rendered and inspected all topics. measured checks found zero text overlaps and zero line crossings through labels.
validated native elements, unchanged reference, frame membership, unique IDs, font settings, equation-free new labels, embedded fonts, README links, and all18 gallery selections.
local-file loading, editable/export links, enlargement, drag panning, keyboard navigation, and mobile width checks pass.
results are recorded in render-report.json, validation.json, and viewer-validation.json.
no production simulation code changed. phase.py reading is complete; thermal.py remains the next file after this visual clarification.

## phase.py equation-only companion - 2 november 2026

created docs/diagrams/phase-math with17 sheets matching the concept-diagram slugs.
artwork contains short labels, symbol definitions, units, and equations. no explanatory paragraphs.
tools/build_phase_equations.py holds the source and renders78 mathematical blocks with MathJax at36 em pixels.
Excalidraw embeds mathematical SVG images and preserves LaTeX in image metadata. titles and group labels remain native Excalifont36 text.
individual .tex snippets and a complete standalone equations.tex document are included.
the complete source compiles successfully with the desktop LaTeX compiler.
all78 vector images parse as valid XML and decode in the browser. checked all17 sheets, with no overlapping elements.
tools/render_excalidraw_atlas.mjs now carries embedded images into the combined atlas. all78 image assets are present in the17-frame math atlas.
fixed root-only SVG dimension insertion in the new builder so nested MathJax SVGs retain their own attributes.
existing concept gallery now links to the matching equation sheet and back.
offline viewing, download targets, cross-links, keyboard navigation, enlargement, drag panning, and mobile width checks pass.
no production simulation code changed.

## thermal walkthrough begins - 3 november 2026

introduced the source-to-observer lag model and covered the coefficient functions at the start of thermal.py.
reuse the established thermal ODE. explain a lag residue as steady temperature rise per watt contributed by that lag, and sum lag rises at an observer.
derive the first-order hold by integrating a linear power ramp against the exponential memory of one lag. endpoint weights sum to the constant-hold weight. later heating has more influence on the final temperature because less has decayed.
example - tau=h=10 us, x_start=0, residue=10 K/mW, power ramps from 0 to 1 mW. a=exp(-1), b_start=1-2/exp(1), b_end=exp(-1), and x_end=3.679 K.
calculate_linear_hold_lag_weights returns dimensionless weights. calculate_linear_hold_coefficients multiplies the two power weights by the residue and handles arrays. calculate_constant_hold_coefficients adds those power gains.
expm1 protects 1-exp(-y), and a fifth-order series protects the remaining subtraction when y=h/tau<1e-3. distinguish this numerical treatment from the within-step input hold assumption.
existing coefficient and ramp tests provide implementation checks. no tests rerun for the explanation.
next - advance_thermal_state_for_world, observer sums, and the known-heat/source-gain split. defer interpretation of ROM acceptance constants and cross-ring timing tables until their use.

## ramp weights and applying thermal states - 3 november 2026

user prefers the pulse-first explanation. start with a concrete question or prediction, follow the physical intuition, then derive the equation and map to code.
clarified the integrating factor through the product rule and interpreted the exponential kernel as remaining heat contribution after h-s seconds of cooling.
derive ramp weights by decomposing the power into falling and rising unit ramps. use v=s/h to integrate the rising weight by parts. add the two ramps to recover the constant-power weight and obtain the falling weight.
same-energy example - tau=h=10 us, residue=10 K/mW, starting state zero, endpoint powers 0 and 1 mW. rising ramp gives3.68 K and falling gives2.64 K.
covered advance_thermal_state_for_world and the caller-selected-step equivalent. each lag selects a source, retains old warmth, and adds the weighted new heat times the source residue scale.
covered write_observer_temperatures_for_world. each observer starts at base temperature and sums its contiguous lag-state slice.
next - batched and fused wrappers add no physics. then separate_known_heat_and_source_gain_for_observer, which isolates the unknown source response used in the implicit thermal solve.

## isolating one unknown heat source - 11 november 2026

user prefers Lockhart-style setup and intuition. define the model and explain why the construction works. omit routine substitutions and integration by parts unless asked.
clarified that ds/tau converts steady rise r*P to the source contribution during ds, equivalent to energy P*ds divided by effective heat capacity tau/r.
proved b0+b1=1-a directly by adding the two ramp integrands at each instant. both use the same cooling kernel.
skipped shared-row, validation, batched, and fused wrappers as storage or execution variants of existing equations.
covered separate_known_heat_and_source_gain_for_observer. retain old heat from every lag, add new known-source heating, and collect the held unknown source's gains separately. returned known_rise_k excludes base temperature. source scales apply to new heat only.
corrected caller distinction - reference engine calls this helper for heater resistance feedback. the compiled engine uses equivalent split/gain helpers. selfheat.py assembles an analogous split for absorption with its own lag kinds and cross-ring handling.
existing observer split test checks against a full state update with known power. no tests rerun.
next - thermal ROM artifact meaning, integrity helpers, and the physical interpretation of stored lag parameters and quality thresholds.

## saved thermal models - 11 november 2026

covered thermal.py from the artifact path and checksum helpers through warn_about_rom_quality.
start from the question of what to retain from finite-element heat conduction for a compact source-to-observer response.
show a unit step as the sum of lag rises with shared time constants and pair-specific signed residues. interpret the sum as the modeled temperature rise.
self_res indexes source, observer, and time constant. cross_res adds a centre-distance grid with a radial-symmetry assumption. site offsets record geometry used for extraction.
verified the saved inring_noundercut_160 arrays. 22 time constants, 5 source kinds, 4 observer kinds, and 21 distances. the unscaled heater-to-ring response to 1 mW gives about .608 K at 1 us, 2.841 K at 1 ms, and 2.845 K at steady state.
explain schema/checksum and record shape checks separately from stored accuracy metrics. name and skip path and serialization mechanics after their purpose.
sidecar checks include step error relative to steady rise, frequency magnitude and phase, bank superposition, and presence of fast and slow time constants. quality failures warn. saved bank discrepancy is 13.9 percent against 10 percent target. self and nearest summary figures and all-pairs figures have different scope.
read existing file integrity tests. no test suite rerun. example calculated directly from artifact arrays.
next - validate_site_coordinates_um and LayoutSites, then ThermalScales and InterimRom in code order.

## thermal site geometry

covered validate_site_coordinates_um and LayoutSites through from_sites.
start with the difference between a site's coordinates and its ring attachment. two paths with different destination coordinates can have different gains even when the destination belongs to the same ring.
use the layout test's rings at (0,0) and (35,0) um and PD1 at (35,20) um. own heater separation is20 um and other heater separation is about40.3 um.
coordinate validator normalizes one point to a row and checks shape and expected count. constructor also checks sensor attachment indices and fills missing names.
line creates a regular bank. from_sites routes named coordinates by kind, resolves ring indices, fills missing ring centres from pitch, and fills missing driver positions from a shared site if supplied.
missing PD positions use model offsets during assembly. missing driver rows can omit a driver source, and absent driver coordinates can use an extracted default when available.
temperature sensor attachment chooses a ring, bank centroid, assumed die point, or explicit site. referenced sites are included once. the die fallback is 1000 um above the centroid and is a geometry assumption.
existing layout tests cover generated placements, defaults, shared drivers, and duplicate sensor prevention. no tests rerun.
next - ThermalScales. distinguish changing steady heating strength from changing response time, then examine the coupled resistance scaling hypothesis.

## walkthrough focus correction

LayoutSites and the record definitions get a one-line handoff. spend explanation on calculations that affect the thermal response. updated TASTE.md accordingly.
covered calculate_crosstalk_time_constant_s - source-to-victim distance, diffusion-inspired near-field scaling, empirical far cap, minimum time, and literal switch. distinguish the effective rise time from a transport delay and from the steady coupling fraction.
next - calculate_site_coupling_fraction. explain its assumed distance dependence, floor, and magnitude separately from crosstalk timing.

## steady thermal coupling of sites

account for the preceding ThermalScales and InterimRom records briefly. track the gain and time scaling choices for calculate_pair_dc_scale, calculate_shared_pair_time_scales, and replace_package_tail_preserving_dc_gain. track the interim lag shares for append_interim_heat_path_lags.
covered calculate_site_coupling_fraction. distinguish a ratio of steady temperature gains from the response time. explain the 1/d shape using steady spreading from an ideal point source and identify its fitted anchor, package floor, and upper cap as interim assumptions.
site gain uses centre separation. timing uses source-to-victim separation for a ring of finite radius. ring-to-ring local gains use neighbour ranks, a separate rule in assembly.
illustrative default calculation - at180 um, 3 percent times60/180 gives1 percent, clipped to1.5 percent. at a 6100 K/W reference gain and1 mW input the site rise is .0915 K.
existing test checks that changing ring radius changes site timing while leaving DC gain unchanged at fixed centre positions. no tests rerun.
next - ThermalSystem and its methods in order, giving storage and wrappers brief coverage and explaining only new calculations.

## assembled thermal record and neighbour ranks

covered ThermalSystem in order with brief links for storage, counts, existing coefficient and temperature helpers, initial states, lookups, and kernel arrays. steady_state uses the familiar r times P at fixed power.
covered the assembly setup helpers through _Lags, _Elements, and source/observer placement briefly. keep setup one line per group and link directly to the code.
covered calculate_neighbor_ranks_and_distances. classify the two smallest distinct distances from each ring, then take the smaller rank in either direction for each pair. equal-distance neighbours share ranks. this feeds discrete crosstalk gain categories in the interim model.
example rings at0,20,60 um. ring1 sees ring2 as second, ring2 sees ring1 as first. both directions take first. symmetric rank does not itself guarantee identical gains when ring parameters differ.
existing regular-bank test checks the crosstalk fractions. no tests rerun.
next - append_interim_heat_path_lags from its start. account briefly for the two already covered distance helpers, then explain the three same-ring heater-to-ring contributions and subsequent pair choices in code order.

## interim heater-to-ring response

covered start of append_interim_heat_path_lags through the same-ring heater-to-ring branch. the distance helpers reuse the timing and site-gain laws. remaining input parameters are explained at their branches.
model the rise after a heater step as two local time scales and a small package contribution. shares divide steady rise, with the local 43/57 split occupying the remaining95 percent after reserving5 percent for the package. defaults are 3.2 us,13 us,4 ms and shares .4085,.5415,.05.
for default 6100 K/W and1 mW, computed end rise at100 us is5.801 K and steady rise is6.1 K. the residual drift is primarily the package term. give physical purpose before the code that adds three lags.
existing test checks the chosen gains and time constants. these are interim assumptions informed by reference data. no tests rerun.
next - same-ring heater-to-heater, waveguide and junction-to-ring, and reciprocal waveguide and junction-to-heater paths at the next branches.

## same-ring heater and waveguide heat paths

covered the remaining same-ring branches in append_interim_heat_path_lags. heater-to-heater shares the heater-to-ring response and adds a local contribution with gain (heater_self_ratio-1)*Z0. its default time is1 us.
waveguide and junction heating to the ring use total gain z*Z0, with f_sh of that gain in the extra .5 us term and the rest in the established three-term response. under the default f_sh=(z-1)/z the latter retains gain Z0. return to the choice of default when covering parameter preparation and its passive-conduction rationale.
waveguide/junction-to-heater uses the reciprocal heater-to-ring response. explain the swap of heating and measurement regions and distinguish implementation checks from device validation.
next - cross-ring and site branches of append_interim_heat_path_lags. connect previously studied rank, timing, and site gain to how each path is built, with special attention to unequal reference gains and reciprocity.

## interim cross-ring and site heat paths

covered the remaining branches of append_interim_heat_path_lags. distinguish heat deposited in a ring waveguide from the straight bus waveguide.
rank selects the ring-to-ring gain fraction. mixed heater and ring-waveguide paths use the reference gain of the ring that owns the heater, in both directions. matching endpoint types use the geometric mean of both rings' reference gains. the default uses one distance-based lag. the self-shape option uses the source ring's three-term shape, so matching settled gains need not imply matching warmup curves when those shapes differ.
site paths use the source ring reference if available, then the observer ring, then the bank mean. the gain uses site centre distance and the time law subtracts a radius at each ring-sized endpoint. existing tests cover the timing geometry and reciprocal ring-path responses in tested cases.
next - append_extracted_heat_path_lags. explain when assembly uses the saved same-ring fit and when it looks up or interpolates gains by distance.

## extracted heat paths on a layout

covered append_extracted_heat_path_lags. clarify that waveguide absorption heats the ring waveguide and that the ring temperature readout represents where light travels within the ring waveguide. the straight bus waveguide is a distinct optical path.
use the saved same-ring gains if the required driver, monitor photodiode, or temperature sensor offset is within 1 um of the extraction geometry. moved same-ring sites and other paths use straight-line centre separation and interpolate each signed gain at a fixed time constant. outside the table the code warns and holds the endpoint. an empty distance table returns zero, and unsupported kinds are recorded in metadata.
assembly writes one term per nonzero gain, assigns the fast or slow layer by time constant, and marks same-ring terms as eligible for package-tail replacement. the existing synthetic layout test checks assembled settled gains against the tables. no tests rerun.
next - replace_package_tail_preserving_dc_gain. explain why the warmup can change while the eventual rise stays fixed.

## package warmup and settled gain

covered replace_package_tail_preserving_dc_gain. package warmup takes a share of the eligible path's settled temperature rise. the helper assigns that share to one slow term and scales the other eligible gains by one factor to preserve their relative contributions. extra local terms outside the eligible group stay outside that calculation.
example - at a fixed 4 ms tail and 1 mW heater power, raising the tail share from 5 to 10 percent moves the 100 us ring rise from 5.80 to 5.50 K while keeping the eventual rise at 6.10 K.
assembly calls the helper when a tail share is supplied. the replacement time is absolute under later scaling. the gain-preservation calculation requires a nonzero sum of the eligible non-tail gains when the eligible total is nonzero.
three targeted thermal tests passed, covering extracted layout assembly and preservation of settled gain, gain ratios, and the absolute tail time constant.
next - calculate_pair_dc_scale and calculate_shared_pair_time_scales. connect the selected scale factors to what changes in the step response.

## thermal gain and time scaling

covered calculate_pair_dc_scale and calculate_shared_pair_time_scales, including their use in assemble. matching source and observer gain rules multiply per simulation world. the resistance hypothesis also applies that gain factor to time constants. crosstalk strength scales gains separately, and explicitly fixed package times keep their assigned values.
for a 1 mW heating step, illustrative terms of -1 K/mW at 1 ms and +2 K/mW at 2 ms give a smooth rise to 1 K. doubling only the slow time changes the 1 ms rise from +0.155 K to -0.190 K. applying one factor to both time constants preserves their cancellation and changes elapsed time by a common scale.
assembly selects paths with both signs in at least one world and adjustable terms in both layers. per world, use the clipped fraction of the nonfixed response reached by the split time to blend the fast and slow factors on a logarithmic scale. a zero settled gain uses the slow factor. the blend is a modeling choice, while the free-response time stretch follows algebraically.
20 targeted thermal tests passed for scaling rules and layer time scaling. next - finish assemble from scaling through lag pruning, observer grouping, and optical lag labels, then cover interim parameter preparation in file order.

## assembled heat paths and the runtime handoff

finished assemble. the zero pruning threshold removes terms whose scaled gains vanish in every world. a positive threshold removes a term when its gain magnitude stays at or below the threshold in every world. sorting puts each observer's terms in one slice, with obs_ptr built from their counts.
trace absorbed power from one ring to its own waveguide, another ring's waveguide, and a heater readout. the local waveguide participates in the implicit solve, the other ring starts from previous absorbed power and can refresh it on extra sweeps, and the heater readout receives new absorbed power after the solve. opt_lags selects the two paths updated using the solved power after the bank solve.
covered interim parameter preparation and the assembly wrapper briefly. scalars, world vectors, and world-by-ring matrices feed the same equations. the default optical self-heating share follows from holding the shared gain at the heater reference gain. four targeted assembly and self-heating tests passed.
next - simulate and the response queries. distinguish advancing a known power history from computing step and other responses directly from the assembled gains and time constants.

## known power histories and periodic heating

covered simulate briefly. it advances existing lag updates for a supplied power history, uses the selected constant or linear hold between samples, and returns observer temperatures at the sample boundaries. validation replicas use it for prescribed aggressor heating. the thermal response selection and summation helpers group terms by source and observer.
covered frequency_response. use one heater with a steady bias plus a sinusoidal variation and follow the waveguide temperature after startup fades. derive r/(1+j*omega*tau) by inserting sinusoidal power and temperature into the lag ODE. sum complex gains before reading magnitude and phase. example - r=2 K/mW, tau=1 ms, and a 1 mW swing near 159 Hz give about 1.41 K of swing and a 45 degree lag.
five targeted tests passed for linear-hold ramps and frequency response against the state-space calculation. next - step_response, ramp_response, and dc_gain. reuse the step formula and explain how the ramp curve follows from adding staggered steps.

## step, ramp, and settled heating

covered step_response, ramp_response, and dc_gain. start with one heated piece and the energy balance. for held power, the remaining temperature gap decays exponentially, giving the step curve. build a ramp by adding permanent power increments at successive start times. integrate each increment's step response over its available warming time.
illustrative gain 2 K/mW and time constant 1 ms. a 1 mW step gives 1.26 K after 1 ms. a ramp reaching 1 mW at that instant gives 0.74 K. the query outputs are per watt for a step and per watt per second for a ramp. settled gain sums the lag gains and is also used in the runner's static calculation.
ten targeted tests passed. next - state_space. derive the matrices by writing the familiar lag equations and the observer sums together.

## thermal state-space representation

covered state_space. follow one heater feeding two contributions to the same waveguide temperature. divide each lag balance by its time constant to get the diagonal decay entries and the heater input column. the observer row adds both temperature contributions, and power changes the temperature rate immediately while the temperature stays continuous.
the controller model uses the matrices to build a local thermal block. three targeted tests passed against the frequency response and exact constant- and linear-hold updates.
next - account briefly for reciprocity_error and the settled optical self gain, then derive the bound on using previous-step absorbed power for cross-ring heating.

## bounding the one-step cross-ring heating approximation

covered reciprocity_error and selfheat_dc_k_per_w briefly. trace a change in one ring's temperature through its absorbed power and the temperature rise it produces in a neighbour during one step. the held-power gain is r*(1-exp(-h/tau)) = c0+c1. multiply its magnitude by the source ring's absorption slope bound and sum the incoming terms.
illustrative example - 200 K/W, 100 us, and 2 mW/K give about 0.004 K/K at a 1 us step. the bound is on the direct effect of using stale power, with the same starting thermal state and under the assumed slope bound. realization estimates that slope from the resonance model and checks the worst gain against 0.05 when self-heating is enabled. extra solver sweeps can refresh cross-ring absorbed power.
two targeted tests passed for the gain threshold and coupled sweeps. next - calculate_conductivity_residue_scale. explain how warmer materials change the resistance of a heat path.

## temperature-dependent conductivity and end of thermal.py

covered the physical idea behind calculate_conductivity_residue_scale. derive the weighted conductivity ratios by adding series thermal resistances and dividing by their reference total. the default weights represent assumed shares of that reference resistance. the model evaluates the three material fits at a common temperature.
at 378.15 K relative to 300 K, the default film, oxide, and substrate resistance ratios are about 1.123, 0.926, and 1.351. their weighted sum is 0.977. the helper is available for analysis and has no runtime caller in the current simulator. its targeted test passed. the remaining aliases only expose earlier definitions under established names.
thermal.py walkthrough complete. the next proposed file is selfheat.py. start by tracing one thermal step where the new ring temperature determines its absorbed power and that same power contributes to its temperature.

## selfheat.py — one ring at the end of one step

covered the opening through the starting residual and search direction in solve_ring_temperature. plot absorbed power and the power required to reach each trial temperature from the same starting state. their intersection supplies the endpoint. distinguish this finite-step line from the heat-loss line in the equilibrium plot. the optical heating input is held at its endpoint value during the step.
the one-ring study test passed for all three stable-branch comparisons of a 1 us step against a 10 ns step. next - how the solver uses a bound on curvature to approach the first root from the previous temperature, and what it does if the bounds or iteration budget fall short.

## following the first root of the one-ring step

finished solve_ring_temperature. use a single absorption peak at 304 K and a straight required-power line with intersections at 301, 302, and 305 K. starting at 309 K, following the tangent alone lands at 301.49 K and skips two crossings. the curvature bound limits how quickly the current slope can change. integrating the fastest allowed closing rate gives the safe trial distance. the solver then evaluates the actual absorption there.
the example returned 308.12743 K after one trial and converged to 305 K in ten. six targeted solver tests passed, including first-root selection, fallbacks, and failure reporting. next - skip the no-op commit helper and start implicit_step_b. trace one ring's accepted power into the downstream ring's optical input and the bank's thermal states. return briefly to how the caller handles an unfinished solve.

## how much of the plant is covered? · 25 november 2026

the required structure check and runtime annotation tests cover every definition in the ten plant modules. the package initializer supplies the reading order. the original public names and Python hooks still refer to the category-prefixed implementations.

| part of the model | what the comments explain |
| --- | --- |
| phase and optics | how temperature, bias and wavelength set phase, then how circulating fields produce port powers, stored energy and absorption |
| self-heating and thermal | how absorbed power closes the temperature equation, why the solver can exit, and how each lag carries a heat source into the next interval |
| electrical and laser | how DAC codes become heater power or junction voltage, and how carrier drift and noise accumulate on the simulated clock |
| sensing and data path | how signal and dark current become delayed ADC codes, and how data levels and noise produce windowed bit statistics |
| plant and I/O | how reset selects a thermal history, how the coupled plant reaches a fixed point, and which command or measurement a controller sees at an edge |

the advisory model reviewed one function per module. examples include the dark-current law, heater power at fixed voltage and the bracket in the ring-temperature solve. the [linting guide](../../linting/README.md) records the checks, their scope and the distinction between comment coverage and physical meaning.

## selfheat.py reading checkpoint — why follow the first crossing?

finished `solver_ring_temperature`, also available as `solve_ring_temperature`. the residual tests agreement at the end of a finite step. a stable equilibrium requires balanced heating and cooling and a restoring response to a small temperature change. the monitor controller chooses the heater command separately.

in the earlier three-root example, one admissible thermal history starts at 309 K with the heater off. the one-step solve reaches 305 K. integrating the continuous one-lag heat balance gives 304.93405 K at the same time. splitting the interval into ten steps gives 304.93437 K. this comparison checks numerical accuracy for that illustrative ring.

next in file order is `solver_coupled_temperatures_for_world` (`implicit_step_b`), which calls the one-ring solve in bus order and updates the thermal lags.

a warm-start control run produced the same 104 recorded outputs before and after this pass, bit for bit, in each execution mode tested (Numba compiled and pure Python). the focused plant and linting run passed 603 tests with two expected failures.

## selfheat.py — one thermal step for a ring bank

clarified the Newton tangent, the interval set by peak absorption, and the first possible crossing allowed by the curvature bound in `solver_ring_temperature`. each trial targets the same end time.

covered `solver_coupled_temperatures_for_world`. each ring uses the light transmitted by the preceding ring on this sweep. its local absorbed power is solved at its new temperature. heating from another ring uses that source ring's previous absorbed power on the first sweep. further sweeps replace the old contribution by adding only the power difference times the one-step gain. after the last sweep the function writes the local optical heating and the heat reaching other observers into the stored lags. if a ring fails to converge, the bank stops before passing its optical output downstream.

in the two-ring example, ring B received 2 mW of light and absorbed 0.5 mW. its neighbor's absorbed power changed from 0.5 to 1 mW. at a cross gain of 0.02 K/mW the B endpoint was 300.51 K on one sweep and 300.52 K on two. the toy optical fractions were held fixed to isolate the two paths.

skip the batching, history, and workspace wrappers. the Lorentzian helpers support studies and verification. the next plant file in the reading order is `electrical.py` — follow a heater command into watts of heat.

## selfheat.py — full-file reading checkpoint

the earlier checkpoint covered the ring and bank solves. this pass revisits the skipped definitions. the file has 13 module functions and two methods on `SelfHeatWork`. the short names, including `step`, refer to the same implementations.

- one ring — trace the feasible interval, direction of travel, curvature-limited step, Newton step, secant and midpoint fallbacks in `solver_ring_temperature`. distinguish its two success tests and its three failure statuses.
- one bank over time — `solver_coupled_temperatures_for_world` handles the optical bus and cross-ring heat at one endpoint. the verification tests supply their own callback to keep downstream light fixed. `solver_coupled_temperatures` repeats a step across independent worlds. `solver_temperature_history_for_world` repeats it across time for one world. the two workspace methods allocate and carry the state.
- one study curve — `physics_lorentzian_absorption_and_temperature_slope` returns the absorbed power and local slope. the two broadcast helpers and `packing_lorentzian_absorption_parameters` organize the ring and laser values. `physics_lorentzian_absorption_bounds` bounds power, slope and curvature across the specified temperature range.
- one settled ring — `solver_lorentzian_equilibrium_detunings` finds the possible steady states. `solver_lorentzian_fold_detunings` finds the settings where two meet. `physics_lorentzian_bistability_ratio` compares the available peak shift with the threshold to create a pair of folds.

in the worked example, the half-response step from 300 K returns 300.230708 K. at the same external settings the three steady temperatures are 300.586 K, 302 K and 303.414 K. this separates the endpoint search from the equilibrium calculation. all 49 self-heating and kernel parity tests passed.
