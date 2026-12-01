# Select the device inputs for a steady-state measurement on one ring in one world.
from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mrm.params.realization.properties import PlantParams
from mrm.plant import electrical, phase
from mrm.plant.heat.system import ThermalSystem
from mrm.units import C0
from mrm.validation.measurements.buffers import _cache_plant


# Extract the DC temperature rise per watt between this ring's local heat sources and temperature observers.
# The keys used by the measurement equations are two letters. The first selects heater, optical, junction or driver
# heat (h, o, j, d). The second selects ring, heater resistor or monitor photodiode temperature (r, h, p).
# axes - O = temperature observers, S = heat sources.
def _packing_local_thermal_gains(
    system: ThermalSystem,  # system = layout (1) - source and observer indices used by the thermal model - type ThermalSystem
    dc: NDArray[np.float64],  # dc = G (K/W) - steady temperature gain from each heat source to each observer - type float64 ndarray, shape (O, S)
    ring: int,  # ring = n (1) - ring selected for the measurement - type int scalar
) -> dict[str, float]:  # return = gains (K/W) - steady rise per watt for every local source and observer pair - type dict[str, float]
    sources = {"h": system.heater_src, "o": system.wg_src, "j": system.junction_src, "d": system.driver_src}
    observers = {"r": system.ring_obs, "h": system.heater_obs, "p": system.pd_obs}
    gains = {}
    # An absent terminal has no modeled path. A negative index must never wrap around to the last matrix entry.
    for source, src_indices in sources.items():
        # An omitted heat source has no matrix column.
        src = int(src_indices[ring]) if src_indices.size else -1
        # Each observer responds to the same four sources through a different row of the DC gain matrix.
        for observer, obs_indices in observers.items():
            # A missing observer has no temperature row.
            obs = int(obs_indices[ring]) if obs_indices.size else -1
            # The paired letters name this thermal path. An absent endpoint contributes zero rise.
            gains[source + observer] = float(dc[obs, src]) if obs >= 0 and src >= 0 else 0.0
    # The measurement inverts the heater-to-ring temperature response to find a required heater power.
    if not gains["hr"] > 0:
        raise ValueError("the thermal system has no heater -> ring path for this ring")
    return gains


class RingMeasurementSetup:
    # Select the ring, its laser line and its hardware from a realized device bank.
    def __init__(
        self: RingMeasurementSetup,  # self = setup (mixed units) - ring inputs used by the steady-state measurement equations - type RingMeasurementSetup
        pp: PlantParams,  # pp = bank (mixed units) - realized device parameters for all worlds and rings - type PlantParams
        *,
        b: int = 0,  # b = world (1) - device realization selected for this measurement - type int scalar
        n: int = 0,  # n = ring (1) - physical ring on the selected device - type int scalar
        topology: str = "add_drop",  # topology = circuit (1) - two-coupler add-drop ring or single-bus all-pass test structure - type str scalar
        driver_law: str | None = None,  # driver_law = drive (1) - physical bench source or heater driver used in the measurement - type str | None
        _cache: dict | None = None,  # _cache = shared (mixed units) - previously prepared bank inputs for repeated measurements - type dict | None
    ) -> None:  # return = None - attach the selected optical, electrical and thermal inputs to this measurement - type None
        # A disconnected drop bus and a two-coupler ring correspond to different physical bench structures.
        if topology not in ("add_drop", "all_pass"):
            raise ValueError(f"topology must be add_drop or all_pass, got {topology!r}")
        self.pp, self.b, self.n, self.topology = pp, int(b), int(n), topology
        # Reuse packed inputs when a sweep visits many rings in the same realized bank.
        self.cache = _cache if _cache is not None else _cache_plant(pp)
        # The ring calculation uses its own emitter and sensor indices within this world's shared thermal matrix.
        self.z = _packing_local_thermal_gains(pp.thermal.system, self.cache["dc"][self.b], self.n)
        self._packing_optical_inputs()
        self._packing_heater_inputs(self.cache["heater"], driver_law)
        self._packing_data_inputs()

    # Extract one entry from a heater parameter, preserving its own shared or independent axes.
    # axes - B = device worlds, N = rings, K = DAC bits.
    def _helper_ring_entry(
        self: RingMeasurementSetup,  # self = setup (1) - selected world and ring of the bench measurement - type RingMeasurementSetup
        values: NDArray[np.float64],  # values = hardware (parameter units) - heater values or per-bit errors, allowing singleton world and ring axes - type float64 ndarray, shape (B, N) or (B, N, K)
    ) -> Any:  # return = selected (parameter units) - one scalar setting or a ring's complete vector of bit errors - type float64 scalar or ndarray, shape () or (K,)
        # Sharing one property, such as resistance, says nothing about which devices share a different property.
        world = self.b if values.shape[0] > 1 else 0
        # Some devices share only the world axis. Inspect the ring axis independently.
        ring = self.n if values.shape[1] > 1 else 0
        return values[world, ring]

    # Select the heater law, its physical limits and this individual DAC's code errors.
    def _packing_heater_inputs(
        self: RingMeasurementSetup,  # self = setup (mixed units) - hardware selected for one ring on the bench - type RingMeasurementSetup
        hw: electrical.HeaterDriverParams,  # hw = heaters (mixed units) - driver limits and DAC errors for the full bank - type HeaterDriverParams
        driver_law: str | None,  # driver_law = drive (1) - bench voltage source, a named hardware driver law or None for the realized device - type str | None
    ) -> None:  # return = None - save the selected drive limits, heater properties and DAC errors for the measurement - type None
        # The selector is shared when the bank contains just one driver-law code.
        self.law = int(hw.law[self.b if hw.law.size > 1 else 0])
        # A voltage applied directly at the bench is measured in volts. The fitted DAC laws use normalized drive.
        if driver_law is not None:
            # The direct bench source bypasses the DAC. Other named laws use its on-chip driver.
            self.law = -1 if driver_law == "bench_voltage" else electrical.DRIVER_LAWS[driver_law]
        # Resistance, temperature coefficient and reference temperature describe the same resistor.
        self.r_cold_ohm = float(self._helper_ring_entry(hw.r_cold_ohm))
        self.tcr_per_k = float(self._helper_ring_entry(hw.tcr_per_k))
        self.tcr_ref_k = float(self._helper_ring_entry(hw.tcr_ref_k))
        # Each hardware law uses the full-scale range of its own controlled quantity.
        self.v_fs = float(self._helper_ring_entry(hw.v_full_scale_v))
        self.i_fs = float(self._helper_ring_entry(hw.i_full_scale_a))
        self.p_fs = float(self._helper_ring_entry(hw.p_full_scale_w))
        # A direct bench source bypasses the on-chip driver's compliance voltage.
        self.v_comp = math.inf if self.law == -1 else float(self._helper_ring_entry(hw.compliance_v))
        self.bits = int(hw.bits)
        # The electrical row kernel expects one DAC with a vector of bit errors and a single integral nonlinearity term.
        self.bit_err_lsb = np.ascontiguousarray(self._helper_ring_entry(hw.bit_err_lsb)[None, :])
        self.inl_bow_lsb = np.array([self._helper_ring_entry(hw.inl_bow_lsb)])
        self._dac_table = None

    # Prepare the selected ring's optical inputs and its on-chip laser powers before upstream filtering.
    def _packing_optical_inputs(
        self: RingMeasurementSetup,  # self = setup (mixed units) - realized ring and laser bank used to reproduce a measurement - type RingMeasurementSetup
    ) -> None:  # return = None - save the cold optical parameters, junction table and laser illumination - type None
        pp, b, n = self.pp, self.b, self.n
        phase_params = self.cache["phase"]
        self.rp = np.array(phase_params.ring[b, n], dtype=float)
        # Removing the drop coupler from a copy leaves the other bench measurements on their original topology.
        if self.topology == "all_pass":
            self.rp[phase.RING_PARAMETER_COLUMN_DROP_POWER_COUPLING] = 0.0
        row = phase_params.helper_junction_table_row(b)
        self.grid = phase_params.grid
        # The optical kernels use four columns sampled at the same junction bias points.
        self.junction_tables = tuple(np.ascontiguousarray(column[row]) for column in (
            phase_params.dneff, phase_params.alpha_fca, phase_params.capacitance, phase_params.r_series))
        rb = np.asarray(pp.optics.backscatter_rb[b, n])
        # Only a nonzero backscattered field couples the counter-propagating waves.
        self.rb = rb if rb.size and np.any(rb != 0) else None
        # The cold wavelength and its reference temperature set the origin for subsequent resonance shifts.
        self.lam_res = float(self.rp[phase.RING_PARAMETER_COLUMN_COLD_RESONANCE_WAVELENGTH])
        self.t_ref = float(self.rp[phase.RING_PARAMETER_COLUMN_REFERENCE_TEMPERATURE])
        # The slope and its relative curvature describe tuning about the supplied expansion temperature.
        self.s0 = float(self.rp[phase.RING_PARAMETER_COLUMN_THERMAL_TUNING_SLOPE])
        self.beta = float(self.rp[phase.RING_PARAMETER_COLUMN_RELATIVE_THERMAL_TUNING_CURVATURE])
        self.t0 = float(self.rp[phase.RING_PARAMETER_COLUMN_TUNING_EXPANSION_TEMPERATURE])
        # Loaded linewidth and mode spacing belong to this physical ring.
        self.q_loaded = float(np.asarray(pp.optics.q_loaded)[b, n])
        self.fsr_hz = float(np.asarray(pp.optics.fsr_hz)[b, n])
        self.line = int(np.asarray(pp.layout.ring_to_line)[n])
        # Incident powers include chip-input loss. Bank protocols apply additional loss through upstream rings.
        transmission = np.asarray(pp.laser.input_transmission).reshape(-1)
        # A one-entry transmission applies to the whole bank. Otherwise select this world before scaling each line.
        self.p_lines_w = np.asarray(pp.laser.power_w, dtype=float)[b] * transmission[b if transmission.size > 1 else 0]
        self.p_line_w = float(self.p_lines_w[self.line])
        # Vacuum wavelength is the speed of light divided by optical frequency.
        self.lam_lines = C0 / np.asarray(pp.laser.line_freq_hz, dtype=float)[b]
        self.lam_line = float(self.lam_lines[self.line])
        # Other transmit lines can deposit heat and contribute power to the same drop monitor.
        directions = pp.laser.direction
        # An unlabelled comb contains transmit lines only. When directions are recorded, receive lines do not drive the bank.
        tx = [i for i, direction in enumerate(directions) if direction == "tx"] if len(directions) else range(pp.n_lines)
        self.other_lines = np.array([i for i in tx if i != self.line], dtype=np.int64)

    # Select data-drive settings that contribute light modulation, junction heat and driver heat.
    def _packing_data_inputs(
        self: RingMeasurementSetup,  # self = setup (mixed units) - physical device and ring selected for the bench protocol - type RingMeasurementSetup
    ) -> None:  # return = None - save the data swing, rate, transition density and driver heat coefficients - type None
        data = self.pp.datapath
        self.swing_pp_v = float(np.asarray(data.swing_pp_v)[self.b, self.n])
        # A shared world setting has one value even when the bank contains several devices.
        self.level_mode = int(self._helper_world_value(data.level_convention))
        self.bitrate_hz = self._helper_world_value(data.bitrate_hz)
        td = self._helper_world_value(data.transition_density)
        # With no finite transition density, these bench protocols assume independent balanced bits.
        self.transition_density = td if math.isfinite(td) else 0.5
        self._driver_heat_params = tuple(self._helper_world_value(value) for value in (
            data.driver_output_resistance_ohm, data.driver_static_power_w, data.driver_energy_per_transition_j))
        self._monitor_hw = self.cache["monitor"]

    # Select a device-wide property, including the one-element representation of a shared setting.
    # axes - B = device worlds.
    def _helper_world_value(
        self: RingMeasurementSetup,  # self = setup (1) - selected device realization - type RingMeasurementSetup
        values: Any,  # values = property (parameter units) - shared scalar or one hardware value per world - type scalar or array-like, broadcast to (B,)
    ) -> float:  # return = selected (parameter units) - hardware value for the current world - type float scalar
        entries = np.asarray(values).reshape(-1)
        # Every world reads the only entry when a bank shares one physical setting.
        return float(entries[self.b if entries.size > 1 else 0])
