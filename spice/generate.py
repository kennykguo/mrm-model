# write the SPICE netlists of the eight-ring transmit bank from the mrm package.
# run `.venv/bin/python spice/generate.py` from the repository root.
# this script only reads the mrm package and writes files inside spice/.
# load_bank collects every number the netlists need from one realized world.
# the write_* functions turn that record into netlist text.
# spice/README.md explains each output file and each modeling choice.

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SPICE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SPICE_DIR.parent))

from mrm import params  # noqa: E402
from mrm.plant import electrical, phase, sensing  # noqa: E402
from mrm.sim import runner  # noqa: E402
from mrm.units import C0, K_B  # noqa: E402

EXPERIMENT = "experiments/study-steady-pi-lock.yaml"  # nominal lightmatter_2026_eight_ring_transmitter world, static 25 degC, traffic on
BANK = "lightmatter_2026_eight_ring_transmitter"                                             # prefix of the generated bank files

# testbench event times and sizes - spice/verify.py applies the same events to the Python engine
HEATER_STEP_RING = 3          # ring whose heater code steps
HEATER_STEP_CODES = 300       # size of the heater step (codes)
HEATER_STEP_TICK = 101        # plant tick at which the DAC output changes (controller edge 100 plus one tick of latency)
AGGRESSOR_STEP_W = 0.02       # aggressor heater power (W)
AGGRESSOR_STEP_S = 2.0e-4     # time of the aggressor step (s)
BIAS_STEP_V = -0.05           # junction bias step on every ring (V)
BIAS_STEP_S = 2.0e-4          # time of the bias step (s)
LOSS_STEP_DB = 0.5            # added chip input loss (dB)
LOSS_STEP_S = 2.0e-4          # time of the input-loss step (s)
TRANSIENT_STOP_S = 2.0e-2     # length of the step testbenches (s)
HEATER_SWEEP_DOWN_CODES = 3300  # how far below the lock code the bistability sweep goes (codes)
HEATER_SWEEP_UP_CODES = 2700    # how far above the lock code the bistability sweep goes (codes)


# every number of one realized bank that the netlists use, in SI units.
# ring maps a parameter name of the mrm_ring cell to its N per-ring values.
# lag_* arrays have one entry per thermal lag - gain (K/W), time constant (s), source node, observer node.
# lock holds the Python engine's settled state at the warm-start heater codes.
@dataclass
class Bank:
    n_rings: int
    n_lines: int
    bus_order: list[int]
    ring_to_line: list[int]
    ring: dict[str, np.ndarray]
    driver: dict[str, np.ndarray]
    heater: dict[str, np.ndarray]
    monitor: dict[str, np.ndarray]
    supply_power_max_w: float
    supply_current_max_a: float
    lag_gain_k_per_w: np.ndarray
    lag_tau_s: np.ndarray
    lag_source_node: list[str]
    lag_observer_node: list[str]
    observer_nodes: list[str]
    line_wavelength_m: np.ndarray
    line_power_w: np.ndarray
    bias_v: np.ndarray
    swing_v: float
    ones_density: float
    base_temperature_k: float
    heater_codes: np.ndarray
    lock: dict[str, np.ndarray] = field(default_factory=dict)
    # electrical values of the junction and its driver, for spice/circuit - not used by the netlists here
    junction: dict[str, float] = field(default_factory=dict)


# build the Bank record for the nominal world of the example experiment.
# a short open-loop run supplies the warm-start heater codes and the settled lock state.
def load_bank() -> Bank:
    cfg = params.io_load_device(EXPERIMENT)
    result = runner.physics_run_scenario(cfg, controller=None, duration_s=2e-4, heater_code="locked_steady_state", settle=True,
                        uncertainty="nominal", variation="off", seeds=0)
    plant = result.plant
    pp = plant.pp
    n_rings, n_lines = int(pp.n_rings), int(pp.n_lines)
    _require_supported(pp)

    ring_parameters = phase.PhaseParams.packing_ring_phase_parameters(pp)
    rp = ring_parameters.ring[0]
    junction = _fit_junction_law(ring_parameters, pp)
    fill = rp[:, phase.RING_PARAMETER_COLUMN_JUNCTION_FILL_FRACTION]
    length_m = rp[:, phase.RING_PARAMETER_COLUMN_ROUND_TRIP_LENGTH]
    cold_resonance_m = rp[:, phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH]
    group_index = rp[:, phase.RING_PARAMETER_COLUMN_GROUP_INDEX]
    reference_bias_v = rp[:, phase.RING_PARAMETER_COLUMN_REFERENCE_REVERSE_BIAS]
    v_bi, exponent = junction["v_bi_v"], junction["exponent"]
    ring = {
        "lamres": cold_resonance_m,
        "neff": rp[:, phase.RING_PARAMETER_COLUMN_EFFECTIVE_INDEX],
        "ng": group_index,
        "dng": rp[:, phase.RING_PARAMETER_COLUMN_GROUP_INDEX_WAVELENGTH_DERIVATIVE],
        "len": length_m,
        "tref": rp[:, phase.RING_PARAMETER_COLUMN_REFERENCE_TEMPERATURE],
        "s0": rp[:, phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE],
        "beta": rp[:, phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE],
        "t0": rp[:, phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE],
        "k2t": rp[:, phase.RING_PARAMETER_COLUMN_THROUGH_POWER_COUPLING],
        "k2d": rp[:, phase.RING_PARAMETER_COLUMN_DROP_POWER_COUPLING],
        "dk2t": rp[:, phase.RING_PARAMETER_COLUMN_LOG_THROUGH_COUPLING_WAVELENGTH_DERIVATIVE],
        "dk2d": rp[:, phase.RING_PARAMETER_COLUMN_LOG_DROP_COUPLING_WAVELENGTH_DERIVATIVE],
        "alpha": rp[:, phase.RING_PARAMETER_COLUMN_INTRINSIC_POWER_LOSS_PER_LENGTH],
        "anh": rp[:, phase.RING_PARAMETER_COLUMN_NONABSORPTIVE_POWER_LOSS_PER_LENGTH],
        "ctr": rp[:, phase.RING_PARAMETER_COLUMN_LOG_LOSS_RING_TEMPERATURE_DERIVATIVE],
        "cth": rp[:, phase.RING_PARAMETER_COLUMN_LOG_LOSS_HEATER_TEMPERATURE_DERIVATIVE],
        # d(lambda)/lambda = d(n_eff)/n_g turns the ring-level index change into a resonance shift (m per V^mj).
        "kj": cold_resonance_m * fill * junction["index_amplitude"] / group_index,
        # the same index change lowers free-carrier loss (1/m per V^mj).
        "ka": fill * junction["loss_per_index"] * junction["index_amplitude"],
        "vbi": np.full(n_rings, v_bi),
        "mj": np.full(n_rings, exponent),
        "depref": (np.maximum(reference_bias_v + v_bi, 1e-6)) ** exponent - v_bi ** exponent,
        "tin": phase.physics_bus_segment_power_transmission(pp)[0],
    }

    datapath = pp.datapath
    bitrate_hz = float(np.asarray(datapath.bitrate_hz).reshape(-1)[0])
    transition_density = float(np.asarray(datapath.transition_density).reshape(-1)[0])
    series_resistance_ohm = junction["resistance_ohm_m"] / (fill * length_m)
    driver_resistance_ohm = float(np.asarray(datapath.driver_output_resistance_ohm).reshape(-1)[0])
    charge_exponent = 1.0 - junction["capacitance_exponent"]
    driver = {
        "centered": np.full(n_rings, 1.0 if int(np.asarray(datapath.level_convention).reshape(-1)[0]) == 0 else 0.0),
        # charge moved per swing is C0*vbi/mq*((1+V/vbi)^mq) between the levels, and half of charge times swing heats per transition.
        "kq": (0.5 * fill * length_m * junction["capacitance_f_per_m"] * v_bi / charge_exponent * bitrate_hz
               * transition_density * series_resistance_ohm / (series_resistance_ohm + driver_resistance_ohm)),
        "vbi": np.full(n_rings, v_bi),
        "mq": np.full(n_rings, charge_exponent),
        "pdrv": np.full(n_rings, float(np.asarray(datapath.driver_static_power_w).reshape(-1)[0])
                        + float(np.asarray(datapath.driver_energy_per_transition_j).reshape(-1)[0])
                        * bitrate_hz * transition_density),
        "vmin": np.full(n_rings, electrical.JUNCTION_GRID_V_MIN),
        "vmax": np.full(n_rings, electrical.JUNCTION_GRID_V_MAX),
    }

    heater_params = electrical.HeaterDriverParams.assembly_driver_from_plant(pp)
    ones = np.ones(n_rings)
    heater = {
        "r0": ones * np.asarray(heater_params.r_cold_ohm)[0],
        "tcr": ones * np.asarray(heater_params.tcr_per_k)[0],
        "tref": ones * np.asarray(heater_params.tcr_ref_k)[0],
        "vfs": ones * np.asarray(heater_params.v_full_scale_v)[0],
        "vmax": ones * np.asarray(heater_params.compliance_v)[0],
        "full": ones * float((1 << int(heater_params.bits)) - 1),
        "bow": ones * np.asarray(heater_params.inl_bow_lsb)[0],
    }

    monitor_hw = sensing.MonitorHw.assembly_monitor_from_plant(pp)
    pr, pw = monitor_hw.pr[0], monitor_hw.pw[0]
    monitor = {
        "resp": pr[:, sensing.PR_RESP] * pw[sensing.PW_GAIN_SCALE],
        "idark": ones * pw[sensing.PW_DARK_I0],
        "tdark": ones * pw[sensing.PW_DARK_T0],
        "eak": ones * pw[sensing.PW_DARK_EA] / K_B,
        "lsb": ones * pw[sensing.PW_LSB],
        "gerr": pr[:, sensing.PR_GAIN_ERR],
        "offs": pr[:, sensing.PR_OFFSET],
        "ibase": pr[:, sensing.PR_IBASE],
        "tc": ones * pw[sensing.PW_TEMPCO],
        "tadc": ones * pw[sensing.PW_T_REF],
        "full": ones * float((1 << int(pp.monitor.adc_bits)) - 1),
    }

    thermal_system = pp.thermal.system
    source_nodes = [_source_node(name) for name in thermal_system.src_names]
    observer_nodes = [_observer_node(name) for name in thermal_system.obs_names]

    truth = result.truth_final
    bias_params = plant.bias_params
    bias_scenario_v = float(np.mean(truth.fields["bias_v"]))
    bias_lsb_v = float(np.asarray(bias_params.physics_bias_voltage_per_code).reshape(-1)[0])
    bias_min_v = float(np.asarray(bias_params.v_min_v).reshape(-1)[0])
    # the bias DAC rounds the scenario bias to its nearest code.
    bias_v = bias_min_v + np.rint((bias_scenario_v - bias_min_v) / bias_lsb_v) * bias_lsb_v
    lock = {name: np.asarray(truth.fields[name])[0].astype(float) for name in (
        "t_ring_k", "t_heater_k", "t_pd_k", "p_heater_w", "p_abs_w", "p_drop_w", "i_monitor_a", "detuning_m",
        "reloma", "p_in_w")}
    lock["p_out_w"] = np.asarray(truth.p_out_w)[0].astype(float)

    return Bank(
        n_rings=n_rings, n_lines=n_lines,
        bus_order=[int(n) for n in pp.layout.bus_order], ring_to_line=[int(n) for n in pp.layout.ring_to_line],
        ring=ring, driver=driver, heater=heater, monitor=monitor,
        supply_power_max_w=float(np.asarray(heater_params.supply_power_max_w).reshape(-1)[0]),
        supply_current_max_a=float(np.asarray(heater_params.supply_current_max_a).reshape(-1)[0]),
        lag_gain_k_per_w=np.asarray(thermal_system.res_k_per_w)[0], lag_tau_s=np.asarray(thermal_system.taus_s)[0],
        lag_source_node=[source_nodes[s] for s in thermal_system.lag_src],
        lag_observer_node=[observer_nodes[o] for o in thermal_system.lag_obs],
        observer_nodes=observer_nodes,
        line_wavelength_m=C0 / np.asarray(pp.laser.line_freq_hz, float)[0],
        line_power_w=(np.asarray(pp.laser.power_w, float) * np.asarray(pp.laser.input_transmission, float))[0],
        bias_v=np.full(n_rings, bias_v),
        swing_v=float(np.asarray(datapath.swing_pp_v, float).reshape(-1)[0]),
        ones_density=0.5,   # balanced data, the scenario default
        base_temperature_k=float(np.asarray(truth.fields["t_base_k"])[0, 0]),
        heater_codes=np.asarray(result.manifest_inputs["warm_start"]["heater_code"], float)[0],
        lock=lock,
        junction={"capacitance_f": float(np.mean(fill * length_m)) * junction["capacitance_f_per_m"],
                  "capacitance_exponent": junction["capacitance_exponent"],
                  "series_resistance_ohm": float(np.mean(series_resistance_ohm)),
                  "driver_resistance_ohm": driver_resistance_ohm, "bitrate_hz": bitrate_hz,
                  "transition_density": transition_density},
    )


# stop when the realized world uses physics that the netlists do not carry.
# each check names the feature so a silent mismatch cannot reach a netlist.
def _require_supported(pp) -> None:
    checks = {
        "more than one world": int(pp.batch) == 1,
        "ring backscatter": not np.any(np.asarray(pp.optics.backscatter_rb) != 0),
        "a current or power heater driver": int(np.asarray(pp.heater.driver_mode).reshape(-1)[0]) == 0,
        "heater slew or settling": (np.all(np.isinf(np.asarray(pp.heater.slew_codes_per_s)))
                                    and not np.any(np.asarray(pp.heater.settle_tau_s) != 0)),
        "monitor stray-light background": not np.any(np.asarray(pp.monitor.background_fraction) != 0),
        "an ADC shared between rings": int(pp.monitor.channels_per_adc) == 1,
        "an ADC reference at the photodiode": str(pp.monitor.adc_ref_site) == "package_base",
        "self-heating switched off": int(pp.flags.self_heating) == 1,
    }
    unsupported = [name for name, supported in checks.items() if not supported]
    if unsupported:
        raise NotImplementedError(f"the SPICE model does not cover: {', '.join(unsupported)}")


# recover the closed-form depletion law behind the plant's junction table.
# the table is dn(V) = D*((V+vbi)^m - vbi^m), alpha(V) = alpha0 - c*dn(V), c'(V) = c0'*(1+V/vbi)^(-mc).
# fit D, c and mc from table points, then confirm the closed forms reproduce every grid point.
# returns a dict of scalars for a full-circumference junction.
def _fit_junction_law(ring_parameters: phase.PhaseParams, pp) -> dict[str, float]:
    grid_v = ring_parameters.grid
    index_change = ring_parameters.dneff[0]
    loss_per_m = ring_parameters.alpha_fca[0]
    capacitance_f_per_m = ring_parameters.capacitance[0]
    v_bi = float(np.asarray(pp.junction.v_bi_v).reshape(-1)[0])
    exponent = float(np.asarray(pp.junction.depletion_exponent).reshape(-1)[0])
    depletion = (grid_v + v_bi) ** exponent - v_bi ** exponent
    last = grid_v.size - 1
    index_amplitude = index_change[last] / depletion[last]
    loss_per_index = (loss_per_m[0] - loss_per_m[last]) / (index_change[last] - index_change[0])
    zero_bias_capacitance = float(np.interp(0.0, grid_v, capacitance_f_per_m))
    capacitance_exponent = -np.log(capacitance_f_per_m[last] / zero_bias_capacitance) / np.log1p(grid_v[last] / v_bi)
    fitted = {
        "index change": (index_amplitude * depletion, index_change),
        "loss": (np.interp(0.0, grid_v, loss_per_m) - loss_per_index * index_amplitude * depletion, loss_per_m),
        "capacitance": (zero_bias_capacitance * (1.0 + grid_v / v_bi) ** (-capacitance_exponent), capacitance_f_per_m),
    }
    for name, (closed_form, table) in fitted.items():
        if not np.allclose(closed_form, table, rtol=1e-9, atol=1e-12 * np.max(np.abs(table))):
            raise NotImplementedError(f"junction {name} table is not the analytic depletion law")
    if np.min(loss_per_m) <= 0.0:
        raise NotImplementedError("junction free-carrier loss reaches its zero floor inside the bias range")
    return {"v_bi_v": v_bi, "exponent": exponent, "index_amplitude": float(index_amplitude),
            "loss_per_index": float(loss_per_index), "capacitance_f_per_m": zero_bias_capacitance,
            "capacitance_exponent": float(capacitance_exponent),
            "resistance_ohm_m": float(ring_parameters.r_series[0][0])}


# netlist node that carries a thermal source's power (W).
def _source_node(name: str) -> str:
    for prefix, node in (("heater", "p_heater"), ("waveguide_absorption", "p_abs"), ("junction", "p_junction"),
                         ("driver", "p_driver")):
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            return node + name[len(prefix):]
    return "p_" + name.replace("aggressor", "aggr")


# netlist node that carries a thermal observer's temperature (K).
def _observer_node(name: str) -> str:
    for prefix, node in (("ring_mode_weighted", "t_ring"), ("heater_resistor", "t_heater"), ("monitor_pd", "t_pd")):
        if name.startswith(prefix):
            return node + name[len(prefix):]
    return "t_" + name


# format a number for a netlist with enough digits to round-trip a float.
def num(value: float) -> str:
    return f"{float(value):.15g}"


# format `name=value` pairs as continuation lines of an X instance, a few per line.
def _parameter_lines(values: dict[str, float], per_line: int = 4) -> list[str]:
    items = [f"{name}={num(value)}" for name, value in values.items()]
    return ["+ " + " ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]


# break a long list of node names into continuation lines.
def _node_lines(nodes: list[str], per_line: int = 12) -> list[str]:
    return ["+ " + " ".join(nodes[i:i + per_line]) for i in range(0, len(nodes), per_line)]


# cell library - one subcircuit per physical block. only the number of laser lines comes from the bank.
def write_cells(bank: Bank) -> str:
    lines_range = range(bank.n_lines)
    line_blocks = []
    for l in lines_range:
        line_blocks.append(f"""* laser line {l}
Bp{l}   p{l}   0 V=tin*V(in{l})
Bkt{l}  kt{l}  0 V=kthru(V(lam{l}))
Bkd{l}  kd{l}  0 V=kdrop(V(lam{l}))
Bc0{l}  c0{l}  0 V=cos(phase(V(lam{l})-shift(V(tr),V(vlo))))
Bc1{l}  c1{l}  0 V=cos(phase(V(lam{l})-shift(V(tr),V(vhi))))
Bt0{l}  t0{l}  0 V=thru(V(c0{l}),V(a0),V(kt{l}),V(kd{l}))
Bt1{l}  t1{l}  0 V=thru(V(c1{l}),V(a1),V(kt{l}),V(kd{l}))
Bd0{l}  d0{l}  0 V=drop(V(c0{l}),V(a0),V(kt{l}),V(kd{l}))
Bd1{l}  d1{l}  0 V=drop(V(c1{l}),V(a1),V(kt{l}),V(kd{l}))
Bout{l} out{l} 0 V=V(p{l})*((1-V(rho))*V(t0{l})+V(rho)*V(t1{l}))
Bdrp{l} 0 pdrop I=V(p{l})*((1-V(rho))*V(d0{l})+V(rho)*V(d1{l}))
Babs{l} 0 pabs  I=V(p{l})*((1-V(rho))*V(e0)*(1-V(t0{l})-V(d0{l}))+V(rho)*V(e1)*(1-V(t1{l})-V(d1{l})))""")
    pins = lambda stem: " ".join(f"{stem}{l}" for l in lines_range)  # noqa: E731
    return f"""* mrm_cells.lib - building blocks of the microring transmit bank
* written by spice/generate.py - change the generator, not this file
*
* signal nodes carry one physical quantity as a voltage, in SI units -
*   temperature K, optical or heat power W, wavelength m, heater code codes, fractions 1
* electrical nodes (heater terminals, junction levels, photodiode output) carry real volts and amps
* probes with another unit say so in their name (det_pm)
*
* LTspice rejects a time step in which a behavioral source moves by about a volt.
* sources whose output is a code or a detuning in pm switch that rule off with `tripdv=1e9 tripdt=1p`.

* ---------------------------------------------------------------------------
* thermal_lag - one heat path from one source to one temperature readout
*   tau*dx/dt = r*P - x, with x the temperature rise across the cell (K)
*   p   heat source power (W, signal)
*   hi lo  the cell sits in a series chain - a readout is the base plus the sum of its cells
* ---------------------------------------------------------------------------
.subckt thermal_lag p hi lo params: r=1 tau=1
G1 lo hi p 0 1
R1 hi lo {{r}}
C1 hi lo {{tau/r}}
.ends thermal_lag

* ---------------------------------------------------------------------------
* heater - resistor whose resistance rises with its own temperature
*   R = r0*(1 + tcr*(T - tref))
*   hp hn  electrical terminals (V, A)
*   t      heater-resistor temperature (K, signal in)
*   p      dissipated power (W, signal out) - feeds the thermal network
* ---------------------------------------------------------------------------
.subckt heater hp hn t p params: r0=45 tcr=1.4m tref=298.15
.func rhot(t) {{r0*(1+tcr*(t-tref))}}
B1 hp hn I=V(hp,hn)/rhot(V(t))
B2 p 0 V=V(hp,hn)*V(hp,hn)/rhot(V(t))
.ends heater

* ---------------------------------------------------------------------------
* heater_dac - voltage DAC that drives one heater
*   code   DAC code 0..full (signal in)
*   scale  shared supply factor 0..1 (signal in) - see the bank's heater supply
*   req    requested output before the supply limit (V)
*   out    output voltage (V)
*   bow is the INL bow at mid-scale in LSB - bit-weight errors are not modeled
* ---------------------------------------------------------------------------
.subckt heater_dac code scale req out params: vfs=1.6 vmax=1.8 full=65535 bow=0
B1 u 0 V=limit(V(code),0,full)/full
B2 req 0 V=min(vfs*(V(u)+bow*4*V(u)*(1-V(u))/full),vmax)
B3 out 0 V=V(scale)*V(req)
.ends heater_dac

* ---------------------------------------------------------------------------
* nrz_driver - junction voltages of the two data levels, and data-activity heat
*   vbias   reverse bias (V)       swing  data swing (V peak to peak)
*   traffic 1 = driver on, 0 = off
*   vlo vhi reverse voltage at data level 0 and 1 (V), held inside vmin..vmax
*   pj      heat in the junction series resistance (W, signal out)
*   pd      heat in the driver (W, signal out)
*   pj = kq*(q(vhi)-q(vlo))*(vhi-vlo), q(v) = (1+v/vbi)^mq  - half the moved charge times the swing, per transition
* ---------------------------------------------------------------------------
.subckt nrz_driver vbias swing traffic vlo vhi pj pd
+ params: centered=1 kq=1 vbi=0.9 mq=0.5 pdrv=0 vmin=-0.5 vmax=4
Blo vlo 0 V=limit(V(vbias)-(1-0.5*centered)*V(swing),vmin,vmax)
Bhi vhi 0 V=limit(V(vbias)+0.5*centered*V(swing),vmin,vmax)
Bpj pj 0 V=V(traffic)*kq*(pow(1+V(vhi)/vbi,mq)-pow(1+V(vlo)/vbi,mq))*(V(vhi)-V(vlo))
Bpd pd 0 V=V(traffic)*pdrv
.ends nrz_driver

* ---------------------------------------------------------------------------
* monitor_pd - drop-port photodiode
*   I = resp*P_drop + idark*exp(-eak*(1/T - 1/tdark))
*   pdrop  optical power at the photodiode (W, signal in)
*   t      photodiode temperature (K, signal in)
*   iout   photocurrent flows out of this pin (A)
* ---------------------------------------------------------------------------
.subckt monitor_pd pdrop t iout params: resp=1 idark=0 tdark=298.15 eak=4300
B1 0 iout I=resp*V(pdrop)+idark*exp(-eak*(1/max(V(t),1)-1/tdark))
.ends monitor_pd

* ---------------------------------------------------------------------------
* monitor_adc - ideal monitor converter, continuous in time and in value
*   iin   input current (A) - a virtual ground
*   tref  temperature of the ADC voltage reference (K, signal in)
*   code  output code 0..full (signal out)
*   i     the input current as a signal (A, signal out)
*   the integrate-and-dump window, sampling, latency, noise and INL/DNL are not modeled
* ---------------------------------------------------------------------------
.subckt monitor_adc iin tref code i
+ params: lsb=610p gerr=0 offs=0 ibase=0 tc=0 tadc=298.15 full=65535 pga=1
V1 iin 0 0
B2 i 0 V=I(V1)
B1 code 0 V=limit((I(V1)-ibase)*pga/lsb*(1+gerr)/(1+tc*(V(tref)-tadc))+offs,0,full) tripdv=1e9 tripdt=1p
.ends monitor_adc

* ---------------------------------------------------------------------------
* pi_lock - continuous-time form of the drop-monitor PI lock
*   holds the monitor reading at `target` codes on the red (stable) side of the resonance
*   a reading above the target means the ring sits too close to the laser, so the heater code rises
*   mon    monitor code (signal in)
*   dcode  change of the heater DAC code from its start value code0 (signal out)
*   code = code0 + kp*e + ki*integral(e), held inside 0..full, with e = (mon - target)/target
*   kp (codes), ki (codes/s)
* ---------------------------------------------------------------------------
.subckt pi_lock mon dcode params: target=30000 code0=30000 kp=0 ki=1e6 full=65535
Be e 0 V=(V(mon)-target)/target
Gi 0 x e 0 {{ki}}
Ci x 0 1
Ri x 0 1e12
Bc dcode 0 V=limit(code0+kp*V(e)+V(x),0,full)-code0 tripdv=1e9 tripdt=1p
.ends pi_lock

* ---------------------------------------------------------------------------
* mrm_ring - optics of one add-drop microring on the shared bus, {bank.n_lines} laser lines, two NRZ data levels
*   in*  out*  bus power of each line before and after the ring (W, signal)
*   lam*       vacuum wavelength of each line (m, signal in)
*   lamown     wavelength of the line this ring modulates (m, signal in) - used by the two probes only
*   tr th      ring and heater temperatures (K, signal in)
*   vlo vhi    junction reverse voltage at data level 0 and 1 (V)
*   rho        fraction of ones in the data (signal in)
*   pdrop      total drop-port power to the monitor (W, signal out)
*   pabs       total absorbed optical power that becomes heat (W, signal out)
*   reloma     |T1 - T0| of the own line at the through port (1, probe)
*   det_pm     resonance minus own-line wavelength, mean of the two levels (pm, probe) - positive = ring red of the laser
*
*   heat and junction bias move the resonance
*     dep(V)     = (V+vbi)^mj - vbi^mj - depref        depletion law, zero at the reference bias
*     shift(T,V) = s0*((T-tref) + beta/2*((T-t0)^2 - (tref-t0)^2)) + kj*dep(V)
*   the laser then sits at x = lambda - shift on the cold phase curve
*     n(x)  = neff + (neff-ng)*(x-lamres)/lamres - dng*(x-lamres)^2/(2*lamres)
*     phi   = 2*pi*n(x)*len/x                         round-trip phase, 2*pi*m on resonance
*     det_pm = (phi - 2*pi*m)/(dphi/dlambda_res), dphi/dlambda_res = 2*pi*(ng + dng*(x-lamres))*len/x^2
*   intrinsic power loss (1/m), with less free-carrier loss at higher reverse bias
*     aloss = (alpha - ka*dep(V))*exp(ctr*(T-tref) + cth*(Th-tref))
*     a     = exp(-aloss*len/2)                       round-trip field amplitude
*     eta   = 1 - anh/aloss                           share of the lost power that becomes heat
*   with t1 = sqrt(1-kt), t2 = sqrt(1-kd) and D = 1 - 2*t1*t2*a*cos(phi) + (t1*t2*a)^2
*     through = (t1^2 - 2*t1*t2*a*cos(phi) + (t2*a)^2)/D
*     drop    = kt*kd*a/D                             the drop coupler sits half way round the ring
*     lost    = 1 - through - drop
* ---------------------------------------------------------------------------
.subckt mrm_ring
+ {pins("in")}
+ {pins("out")}
+ {pins("lam")}
+ lamown tr th vlo vhi rho pdrop pabs reloma det_pm
+ params: lamres=1.31u neff=2.45 ng=3.94 dng=-1e6 len=42u
+ tref=298.15 s0=65p beta=0 t0=298.15
+ k2t=0.1 k2d=1.5m dk2t=0 dk2d=0
+ alpha=2500 anh=400 ctr=0 cth=0
+ kj=0 ka=0 vbi=0.9 mj=0.5 depref=0 tin=1
.func dep(v) {{pow(max(v+vbi,1u),mj)-pow(vbi,mj)-depref}}
.func shift(t,v) {{s0*((t-tref)+0.5*beta*((t-t0)*(t-t0)-(tref-t0)*(tref-t0)))+kj*dep(v)}}
.func aloss(t,h,v) {{max((alpha-ka*dep(v))*exp(ctr*(t-tref)+cth*(h-tref)),0)}}
.func nx(d) {{neff+(neff-ng)*d/lamres-0.5*dng*d*d/lamres}}
.func phase(x) {{2*pi*nx(x-lamres)*len/max(x,1n)}}
.func slope(x) {{2*pi*(ng+dng*(x-lamres))*len/(max(x,1n)*max(x,1n))}}
.func xmean(lam,t,vl,vh) {{lam-0.5*(shift(t,vl)+shift(t,vh))}}
.func wrap(p) {{p-2*pi*floor(p/(2*pi)+0.5)}}
.func kthru(lam) {{min(k2t*exp(dk2t*(lam-lamres)),1-1e-15)}}
.func kdrop(lam) {{min(k2d*exp(dk2d*(lam-lamres)),1-1e-15)}}
.func den(c,a,kt,kd) {{1-2*sqrt((1-kt)*(1-kd))*a*c+(1-kt)*(1-kd)*a*a}}
.func thru(c,a,kt,kd) {{((1-kt)-2*sqrt((1-kt)*(1-kd))*a*c+(1-kd)*a*a)/den(c,a,kt,kd)}}
.func drop(c,a,kt,kd) {{kt*kd*a/den(c,a,kt,kd)}}
* round-trip field amplitude and heat share at each data level
Ba0 a0 0 V=exp(-0.5*aloss(V(tr),V(th),V(vlo))*len)
Ba1 a1 0 V=exp(-0.5*aloss(V(tr),V(th),V(vhi))*len)
Be0 e0 0 V=limit(1-anh/max(aloss(V(tr),V(th),V(vlo)),1u),0,1)
Be1 e1 0 V=limit(1-anh/max(aloss(V(tr),V(th),V(vhi)),1u),0,1)
* each line block - power at the ring, couplings, cos(phase), through and drop fractions per level, then the three outputs
{chr(10).join(line_blocks)}
* the drop and absorbed powers of all lines add as currents into 1 ohm
Rdrop pdrop 0 1
Rabs  pabs  0 1
* probes of the own line
Brel reloma 0 V=abs(thru(cos(phase(V(lamown)-shift(V(tr),V(vhi)))),V(a1),kthru(V(lamown)),kdrop(V(lamown)))
+ -thru(cos(phase(V(lamown)-shift(V(tr),V(vlo)))),V(a0),kthru(V(lamown)),kdrop(V(lamown))))
Bdet det_pm 0 V=1e12*wrap(phase(xmean(V(lamown),V(tr),V(vlo),V(vhi))))/slope(xmean(V(lamown),V(tr),V(vlo),V(vhi)))
+ tripdv=1e9 tripdt=1p
.ends mrm_ring
"""


# the bank - eight rings on one bus with their heaters, drivers and monitors.
def write_bank(bank: Bank) -> str:
    out = [f"""* {BANK}_bank.lib - eight-ring microring transmit bank, nominal world of preset {BANK}
* written by spice/generate.py from {EXPERIMENT}
*
* drive these nodes ({BANK}_inputs.inc drives all of them at their nominal values)
*   code0..{bank.n_rings - 1}     heater DAC code of each ring, 0..65535
*   vbias0..{bank.n_rings - 1}    junction reverse bias of each ring (V)
*   swing        NRZ data swing (V peak to peak)
*   rho          fraction of ones in the data, 0..1
*   traffic      1 = data drivers on, 0 = off
*   pin0..{bank.n_lines - 1}      optical power of each laser line at the chip input (W)
*   lam0..{bank.n_lines - 1}      vacuum wavelength of each laser line (m)
*   t_base       package base temperature (K)
*   {" ".join(sorted({node for node in bank.lag_source_node if node.startswith("p_aggr")}))}    aggressor heater powers (W)
* read these nodes
*   t_ring* t_heater* t_pd* t_die0   temperatures (K)
*   p_heater* p_abs* p_junction* p_driver*   heat sources (W)
*   p_drop*      optical power at each monitor photodiode (W)
*   i_mon*       monitor photocurrent, light plus dark current (A)
*   mon*         monitor ADC code
*   pout0..{bank.n_lines - 1}     optical power of each line at the bus output (W)
*   reloma*      modulation depth |T1 - T0| of each ring on its own line
*   det_pm*      detuning of each ring from its own line (pm)
*   heat*        heater voltage (V), hscale the shared supply factor
*   pd*          photodiode output wire into its ADC (A flows, held at 0 V)
*   b<k>_<l>     bus power of line l after the ring at bus position k-1 (W)

.include mrm_cells.lib
.include {BANK}_thermal.lib

* small absolute tolerances - optical powers are microwatts to milliwatts on signal nodes
* reltol 1e-4 is deliberate - below 1e-5 the LTspice step control stalls on rounding noise
* numdgt and plotwinsize keep full double precision in the saved waveforms
.options reltol=1e-4 vntol=1e-12 abstol=1e-15 numdgt=15 plotwinsize=0
* go straight to source stepping for the operating point - plain Newton cannot start from zero through cos(phase)
.options noopiter gminsteps=0
"""]
    last_position = len(bank.bus_order) - 1
    for position, n in enumerate(bank.bus_order):
        own_line = bank.ring_to_line[n]
        bus_in = [f"pin{l}" if position == 0 else f"b{position}_{l}" for l in range(bank.n_lines)]
        bus_out = [f"pout{l}" if position == last_position else f"b{position + 1}_{l}" for l in range(bank.n_lines)]
        wavelengths = [f"lam{l}" for l in range(bank.n_lines)]
        out.append(f"* ---- ring {n} - bus position {position}, modulates line {own_line} ----")
        out.append(f"Xdrv{n} vbias{n} swing traffic vlo{n} vhi{n} p_junction{n} p_driver{n} nrz_driver")
        out += _parameter_lines({name: values[n] for name, values in bank.driver.items()}, per_line=7)
        out.append(f"Xring{n}")
        out += _node_lines(bus_in) + _node_lines(bus_out) + _node_lines(wavelengths)
        out.append(f"+ lam{own_line} t_ring{n} t_heater{n} vlo{n} vhi{n} rho p_drop{n} p_abs{n} reloma{n} det_pm{n} mrm_ring")
        out += _parameter_lines({name: values[n] for name, values in bank.ring.items()}, per_line=5)
        out.append(f"Xdac{n} code{n} hscale vreq{n} heat{n} heater_dac "
                   + " ".join(f"{name}={num(bank.heater[name][n])}" for name in ("vfs", "vmax", "full", "bow")))
        out.append(f"Xheat{n} heat{n} 0 t_heater{n} p_heater{n} heater "
                   + " ".join(f"{name}={num(bank.heater[name][n])}" for name in ("r0", "tcr", "tref")))
        out.append(f"Xpd{n} p_drop{n} t_pd{n} pd{n} monitor_pd "
                   + " ".join(f"{name}={num(bank.monitor[name][n])}" for name in ("resp", "idark", "tdark", "eak")))
        out.append(f"Xadc{n} pd{n} t_base mon{n} i_mon{n} monitor_adc "
                   + " ".join(f"{name}={num(bank.monitor[name][n])}"
                              for name in ("lsb", "gerr", "offs", "ibase", "tc", "tadc", "full")))
        out.append("")

    def hot_resistance(n: int) -> str:
        return (f"({num(bank.heater['r0'][n])}*(1+{num(bank.heater['tcr'][n])}"
                f"*(V(t_heater{n})-{num(bank.heater['tref'][n])})))")
    out.append(f"""* ---- shared heater supply ----
* the bank may draw at most {num(bank.supply_power_max_w)} W and {num(bank.supply_current_max_a)} A.
* above either limit every heater voltage is scaled by the same factor hscale.
* hpreq and hireq are the power and current that the requested voltages would draw.
Bhpreq hpreq 0 V=""" + "\n+ +".join(f"V(vreq{n})*V(vreq{n})/{hot_resistance(n)}" for n in range(bank.n_rings)))
    out.append("Bhireq hireq 0 V=" + "\n+ +".join(f"V(vreq{n})/{hot_resistance(n)}" for n in range(bank.n_rings)))
    out.append(f"Bhscale hscale 0 V=min(1,min(sqrt({num(bank.supply_power_max_w)}/max(V(hpreq),1u)),"
               f"{num(bank.supply_current_max_a)}/max(V(hireq),1u)))")
    return "\n".join(out) + "\n"


# the thermal network - one thermal_lag cell per lag of the plant's ThermalSystem, in the same order.
def write_thermal(bank: Bank) -> str:
    out = [f"""* {BANK}_thermal.lib - how heat spreads through the bank
* written by spice/generate.py - {bank.lag_tau_s.size} lags, one cell per lag of the plant's thermal system, same order
* each temperature readout is a series chain of cells standing on t_base.
* cell m adds the rise r*P filtered by tau, where P is the power of its heat source.
* X<m> <source power> <upper node> <lower node> thermal_lag r=<K/W> tau=<s>
"""]
    previous_observer = None
    for m, (source, observer) in enumerate(zip(bank.lag_source_node, bank.lag_observer_node)):
        if observer != previous_observer:
            count = bank.lag_observer_node.count(observer)
            out.append(f"\n* ---- {observer} - {count} heat paths ----")
            position, lower = 0, "t_base"
        position += 1
        upper = observer if position == count else f"{observer}_{position}"
        out.append(f"Xlag{m} {source} {upper} {lower} thermal_lag r={num(bank.lag_gain_k_per_w[m])} "
                   f"tau={num(bank.lag_tau_s[m])}")
        lower, previous_observer = upper, observer
    return "\n".join(out) + "\n"


# the nominal drive - each input is its nominal value plus an offset node that a testbench may drive.
def write_inputs(bank: Bank) -> str:
    out = [f"""* {BANK}_inputs.inc - nominal drive of the bank, at the Python model's warm-start lock point
* written by spice/generate.py
* every input is its nominal value plus an offset node d_<name>.
* an offset node rests at zero - connect a source to it in a testbench to move that input.
*   d_code0..{bank.n_rings - 1} (codes)   d_vbias (V, all rings)   d_swing (V)   d_rho   d_traffic
*   d_lam_pm (pm, all lines)   d_pin_db (dB, all lines)   d_t_base (K)   d_p_aggr* (W)
"""]
    offsets = []

    def drive(node: str, nominal: str, offset: str, gain: str = "", options: str = "") -> None:
        out.append(f"B{node} {node} 0 V={nominal}+{gain}V({offset}){options}")
        if offset not in offsets:
            offsets.append(offset)

    out.append("* heater codes that hold every ring at its lock point")
    for n in range(bank.n_rings):
        drive(f"code{n}", num(bank.heater_codes[n]), f"d_code{n}", options=" tripdv=1e9 tripdt=1p")
    out.append("* junction bias and data")
    for n in range(bank.n_rings):
        drive(f"vbias{n}", num(bank.bias_v[n]), "d_vbias")
    drive("swing", num(bank.swing_v), "d_swing")
    drive("rho", num(bank.ones_density), "d_rho")
    drive("traffic", "1", "d_traffic")
    out.append("* laser lines")
    for l in range(bank.n_lines):
        drive(f"lam{l}", num(bank.line_wavelength_m[l]), "d_lam_pm", gain="1e-12*")
    for l in range(bank.n_lines):
        out.append(f"Bpin{l} pin{l} 0 V={num(bank.line_power_w[l])}*pow(10,V(d_pin_db)/10)")
    offsets.append("d_pin_db")
    out.append("* thermal environment")
    drive("t_base", num(bank.base_temperature_k), "d_t_base")
    for node in sorted({node for node in bank.lag_source_node if node.startswith("p_aggr")}):
        drive(node, "0", "d_" + node)
    out.append("* offset nodes rest at zero")
    out += [f"R{offset} {offset} 0 1k" for offset in offsets]
    out.append("""
* thermal bistability - at these codes a ring can also rest cold and blue of its line.
* the hints start the solver on the locked branch, as the Python warm start does.""")
    out.append(".nodeset " + "\n+ ".join(f"V(t_ring{n})={bank.lock['t_ring_k'][n]:.3f}" for n in range(bank.n_rings)))
    return "\n".join(out) + "\n"


# node lists that the testbenches save - bank-level signals, not the inside of each cell.
def _saved_nodes(bank: Bank) -> list[str]:
    per_ring = ("t_ring", "t_heater", "t_pd", "p_heater", "p_abs", "p_drop", "i_mon", "mon", "reloma", "det_pm", "code",
                "heat", "p_junction", "p_driver", "vbias")
    nodes = [f"{stem}{n}" for stem in per_ring for n in range(bank.n_rings)]
    nodes += [f"{stem}{l}" for stem in ("pin", "pout", "lam") for l in range(bank.n_lines)]
    nodes += [node for node in bank.observer_nodes if node.startswith("t_") and not node[2:].startswith(
        ("ring", "heater", "pd"))]
    nodes += sorted({node for node in bank.lag_source_node if node.startswith("p_aggr")})
    return nodes + ["t_base", "hscale", "swing", "rho", "traffic"]


# shared head of every testbench - title, includes and the list of saved signals.
def _testbench_head(bank: Bank, title: str, notes: str) -> str:
    saved = [f"V({node})" for node in _saved_nodes(bank)]
    save_lines = "\n".join(".save " + " ".join(saved[i:i + 10]) for i in range(0, len(saved), 10))
    comment = "\n".join("* " + line for line in notes.strip().splitlines())
    return f"""* {title}
{comment}
.include {BANK}_bank.lib
.include {BANK}_inputs.inc
* delete the .save lines to keep every node, including the inside of each ring cell
{save_lines}
"""


# the testbenches, as {file name: netlist text}.
def write_testbenches(bank: Bank) -> dict[str, str]:
    ring = HEATER_STEP_RING
    step_s = HEATER_STEP_TICK * 1e-6
    tran = f".tran 0 {num(TRANSIENT_STOP_S)} 0 5u"
    benches = {
        "tb_operating_point.cir": _testbench_head(bank, "operating point - all eight rings locked", """
the bank rests at the warm-start heater codes of the Python model.
compare any node with mrm's settled state - spice/verify.py does this.""") + ".op\n.end\n",

        "tb_heater_step.cir": _testbench_head(bank, f"heater step - ring {ring} code +{HEATER_STEP_CODES}", f"""
open loop. ring {ring}'s heater code steps at {num(step_s * 1e6)} us.
watch V(t_ring{ring}) and V(det_pm{ring}) - fast heater poles, then the 3 ms tail.
watch V(det_pm{ring - 1}) for crosstalk arriving over milliseconds.""")
        + f"Vstep d_code{ring} 0 PULSE(0 {HEATER_STEP_CODES} {num(step_s)} 1n 1n 1 2)\n{tran}\n.end\n",

        "tb_aggressor_step.cir": _testbench_head(bank, f"aggressor step - {num(AGGRESSOR_STEP_W * 1e3)} mW beside ring 0", f"""
open loop. the aggressor heater turns on at {num(AGGRESSOR_STEP_S * 1e6)} us.
every ring warms and drifts red - V(det_pm0) moves most. no loop corrects it here.""")
        + f"Vaggr d_p_aggr 0 PULSE(0 {num(AGGRESSOR_STEP_W)} {num(AGGRESSOR_STEP_S - 1e-6)} 1u 1u 1 2)\n{tran}\n.end\n",

        "tb_bias_step.cir": _testbench_head(bank, f"bias step - {num(BIAS_STEP_V * 1e3)} mV on every junction", f"""
open loop. the reverse bias of every ring steps at {num(BIAS_STEP_S * 1e6)} us.
the junction moves the resonance at once - self-heating then takes part of the shift back.""")
        + f"Vbias d_vbias 0 PULSE(0 {num(BIAS_STEP_V)} {num(BIAS_STEP_S)} 1n 1n 1 2)\n{tran}\n.end\n",

        "tb_input_loss_step.cir": _testbench_head(bank, f"input loss step - {num(LOSS_STEP_DB)} dB less light", f"""
open loop. the chip input loses {num(LOSS_STEP_DB)} dB at {num(LOSS_STEP_S * 1e6)} us.
less absorbed light cools every ring, so each resonance moves blue toward its line.""")
        + f"Vloss d_pin_db 0 PULSE(0 {num(-LOSS_STEP_DB)} {num(LOSS_STEP_S)} 1n 1n 1 2)\n{tran}\n.end\n",

        "tb_heater_sweep.cir": _testbench_head(bank, "heater sweep - thermal bistability of ring 0", f"""
ring 0 starts locked. its heater code ramps {HEATER_SWEEP_DOWN_CODES} codes down, {HEATER_SWEEP_UP_CODES} codes above the lock code, then back.
the other rings stay at their lock codes.
plot V(p_drop0) or V(det_pm0) against V(code0) - the two directions differ.
going down, self-heating holds the ring near its line until the hot branch ends. the ring then cools by about 14 K.
going up, the ring stays cold and blue of its line until it snaps through the resonance onto the hot branch.
between those two codes the ring has two stable states.""")
        + (f"Vsweep d_code0 0 PWL(0 0 10m {-HEATER_SWEEP_DOWN_CODES} 30m {HEATER_SWEEP_UP_CODES} 40m 0)\n"
           ".tran 0 40m 0 10u\n.end\n"),

        "tb_laser_sweep.cir": _testbench_head(bank, "laser sweep - resonance line shapes with self-heating", """
all laser lines move together from 1.5 nm blue to 1.5 nm red of nominal and back in 80 ms.
plot V(p_drop0)..V(p_drop7) or V(pout0) against V(d_lam_pm).
sweeping red, each ring heats and follows the laser, which gives the triangular shape.
sweeping blue, the dip is narrow.""")
        + "Vsweep d_lam_pm 0 PWL(0 0 1m -1500 40m 1500 79m -1500 80m -1500)\n.save V(d_lam_pm)\n.tran 0 80m 0 20u\n.end\n",

        "tb_closed_loop.cir": _closed_loop_testbench(bank),
    }
    return benches


# closed-loop demonstration - a continuous PI lock per ring holds each monitor reading while the aggressor heats the bank.
# the loop here is a readable analog stand-in. the Python controllers are sampled and have latency.
def _closed_loop_testbench(bank: Bank) -> str:
    head = _testbench_head(bank, "closed loop - PI lock on every ring against an aggressor", f"""
each pi_lock cell holds its ring's monitor code at the lock-point value by moving the heater code.
the aggressor heater turns on at 2 ms with {num(AGGRESSOR_STEP_W * 1e3)} mW and off at 12 ms.
compare V(det_pm0) with tb_aggressor_step.cir, where no loop corrects the drift.
V(code0) shows the heater giving back the heat that the aggressor adds.
this loop is continuous. the Python controllers sample at 100 kHz with ADC and DAC latency.""")
    body = []
    for n in range(bank.n_rings):
        monitor_code = bank.lock["i_monitor_a"][n] / bank.monitor["lsb"][n]
        body.append(f"Xpi{n} mon{n} d_code{n} pi_lock target={monitor_code:.1f} code0={num(bank.heater_codes[n])} "
                    "kp=2000 ki=2e8")
    body.append("* start every integrator at zero, so the run begins at the open-loop lock point")
    body.append(".ic " + " ".join(f"V(pi{n}:x)=0" for n in range(bank.n_rings)))
    body.append(f"Vaggr d_p_aggr 0 PULSE(0 {num(AGGRESSOR_STEP_W)} 2m 1u 1u 10m 1)")
    body.append(".tran 0 20m 0 5u\n.end\n")
    return head + "\n".join(body)


# write every netlist into spice/ and report what was written.
def main() -> None:
    bank = load_bank()
    files = {
        "mrm_cells.lib": write_cells(bank),
        f"{BANK}_bank.lib": write_bank(bank),
        f"{BANK}_thermal.lib": write_thermal(bank),
        f"{BANK}_inputs.inc": write_inputs(bank),
        **write_testbenches(bank),
    }
    for name, text in files.items():
        (SPICE_DIR / name).write_text(text)
        print(f"wrote spice/{name} ({text.count(chr(10))} lines)")


if __name__ == "__main__":
    main()
