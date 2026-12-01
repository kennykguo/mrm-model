# Construct the controller specification from the unsampled configuration.
from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from mrm.control.interface.facts import (
    _ADC_SCALED_CHANNELS,
    ON_OUT_OF_RANGE,
    SCHEDULES,
    AdcFacts,
    DacFacts,
    TempSensorFacts,
    UndeclaredChannelError,
)
from mrm.core.device_inputs import helper_design_fingerprint, helper_design_getter
from mrm.control.knowledge import assembly_knowledge_view
from mrm.core.channels import (
    AbiLayout,
    ChannelError,
    ChannelHardware,
    ChannelSpec,
    assembly_channel_ids,
    assembly_hardware_channels,
    assembly_packet_layout,
    assembly_actuator_owners,
    helper_sample_capacity,
)
from mrm.core.timing import TimingError, validation_timing_table


# the fixed interface description given to reset(spec).
# sizes - n_batch (B worlds), n_rings (N rings), n_lines (L laser lines), and samples_per_step (M - the most monitor samples one update can receive).
# timing - tick_s is one simulation tick in seconds.
# period_ticks is the controller update interval - phase_ticks locates the first update.
# tick_jitter_ticks bounds any update delay.
# hardware - adc, heater_dac, bias_dac, temp_sensors, heater_readback, and error_count_period_ticks.
# channels - sensors that can be read and actuators that can be written.
# bindings identifies who controls each actuator - layout gives the compiled array positions.
# layout - bus_order lists rings along the light path.
# line_grid_hz and ring_to_line describe laser frequencies and ring assignments when that knowledge is permitted.
# rules - schedule selects all rings at once or one ring per update (round_robin).
# on_out_of_range selects command clipping or an error.
# nominal is the nominal design, filtered by the permissions in knowledge.
# it does not include random device draws or experiment settings.
# the same interface has the same fingerprint across random seeds and simulated worlds.
# use build() with hardware facts, or from_config() with a model configuration.
@dataclass(frozen=True)
class ControllerSpec:

    n_batch: int
    n_rings: int
    n_lines: int
    tick_s: float
    period_ticks: int
    phase_ticks: int
    samples_per_step: int
    adc: AdcFacts
    heater_dac: DacFacts
    bias_dac: DacFacts
    temp_sensors: tuple
    channels: dict
    bindings: dict
    layout: AbiLayout
    bus_order: tuple
    line_grid_hz: tuple | None = None
    ring_to_line: tuple | None = None
    knowledge: tuple = ()
    nominal: object = None
    schedule: str = "simultaneous"
    on_out_of_range: str = "clip"
    heater_readback: tuple | None = None
    error_count_period_ticks: int | None = None
    tick_jitter_ticks: int = 0

    # store the knowledge tokens as a tuple and filter the nominal design through them.
    def __post_init__(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> None:  # return = None - normalize the knowledge and nominal fields of the frozen spec - type None
        # a controller reads the design only through the knowledge filter (also after dataclasses.replace)
        object.__setattr__(self, "knowledge", tuple(self.knowledge or ()))
        object.__setattr__(self, "nominal", assembly_knowledge_view(self.nominal, self.knowledge))

    # derived facts
    # Controller update rate, 1 / (period_ticks * tick_s).
    @property
    def helper_rate_hz(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> float:  # return = rate (Hz) - controller update rate - type float
        # one update occurs every period_ticks ticks of tick_s seconds.
        return 1.0 / (self.period_ticks * self.tick_s)

    # Controller period, period_ticks * tick_s (s).
    @property
    def helper_period_s(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> float:  # return = period (s) - controller update interval - type float
        # one update occurs every period_ticks ticks of tick_s seconds.
        return self.period_ticks * self.tick_s

    # alias of samples_per_step (M) - maximum monitor samples per ring in one controller update.
    @property
    def helper_samples_per_tick(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> int:  # return = M (samples) - most monitor samples per ring in one controller update - type int
        return self.samples_per_step

    # Per-ring monitor ADC sample rate (Hz), = adc.rate_hz.
    @property
    def helper_adc_rate_hz(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> float:  # return = rate (Hz) - per-ring monitor ADC sample rate - type float
        return self.adc.rate_hz

    # largest monitor ADC code, = adc.full_scale_codes.
    @property
    def helper_adc_full_scale_codes(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> int:  # return = code (codes) - largest monitor ADC code - type int
        return self.adc.full_scale_codes

    # Monitor ADC conversion latency in ticks, = adc.latency_ticks.
    @property
    def helper_adc_latency_ticks(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> int:  # return = latency (ticks) - monitor ADC conversion latency - type int
        return self.adc.latency_ticks

    # values of channel shape symbols - B worlds, N rings, L lines, M samples, and S temperature sensors.
    @property
    def helper_dimensions(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> dict[str, int]:  # return = dimensions (elements) - lengths of the B, N, L, M and S shape symbols - type dict[str, int]
        return {
            "B": self.n_batch,
            "N": self.n_rings,
            "L": self.n_lines,
            "M": self.samples_per_step,
            "S": len(self.temp_sensors),
        }

    # Concrete (B, ...) shape of a declared channel.
    def helper_shape_of_channel(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
        channel: str,  # channel = name (1) - declared channel name - type str
    ) -> tuple[int, ...]:  # return = shape (elements) - concrete channel shape starting with the world axis - type tuple[int, ...]
        # an undeclared channel is reported with the declared names.
        if channel not in self.channels:
            raise UndeclaredChannelError(
                f"channel {channel!r} is not declared for this controller (declared: {sorted(self.channels)})"
            )
        return self.channels[channel].helper_channel_shape(self.helper_dimensions)

    # return the ring index allowed to update, or -1 for all rings.
    # with round_robin, update j selects ring j % n_rings.
    # a delayed update keeps its original
    # update index - j = (tick - phase_ticks) // period_ticks.
    def helper_active_ring_at_tick(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
        tick: int,  # tick = time (ticks) - simulation tick of the controller update - type int
    ) -> int:  # return = ring (1) - zero-based ring allowed to update, or -1 for all rings - type int
        # only round_robin restricts an update to one ring.
        if self.schedule != "round_robin":
            return -1
        # update j = (tick - phase_ticks) // period_ticks selects ring j % n_rings.
        return int((int(tick) - self.phase_ticks) // self.period_ticks) % self.n_rings

    # return one True entry for the active ring, or None when all rings can update.
    # axes - N = rings.
    def helper_active_mask_at_tick(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
        tick: int,  # tick = time (ticks) - simulation tick of the controller update - type int
    ) -> np.ndarray | None:  # return = mask (1) - boolean ring mask with one True entry, shape (N,), or None when all rings may update - type np.ndarray | None
        active_ring_index = self.helper_active_ring_at_tick(tick)
        # a negative ring index means every ring may update.
        if active_ring_index < 0:
            return None
        active_rings = np.zeros(self.n_rings, dtype=bool)
        active_rings[active_ring_index] = True
        return active_rings

    # Actuator channels bound to the controller.
    @property
    def helper_actuator_channels(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> dict[str, ChannelSpec]:  # return = channels (1) - controller-bound actuator channels keyed by name - type dict[str, ChannelSpec]
        return {
            channel_name: channel_spec
            for channel_name, channel_spec in self.channels.items()
            if channel_spec.kind == "actuator"
        }

    # Sensor channels exposed to the controller.
    @property
    def helper_sensor_channels(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> dict[str, ChannelSpec]:  # return = channels (1) - exposed sensor channels keyed by name - type dict[str, ChannelSpec]
        return {
            channel_name: channel_spec
            for channel_name, channel_spec in self.channels.items()
            if channel_spec.kind == "sensor"
        }

    # construction
    # build the interface description from hardware and design settings.
    # convert periods and delays to whole simulation ticks.
    # one TimingError lists all values that cannot fit the tick grid.
    # update jitter must be smaller than the update interval.
    # hw defaults to ChannelHardware() - channels defaults to assembly_hardware_channels(hw, n_lines).
    # bind, scenario_drives, and scenario_offsets determine actuator ownership.
    # expose limits readable sensors - None exposes all of them.
    # a sample block also exposes its sample count.
    # Filtering channels does not change their compiled channel IDs.
    # knowledge controls the nominal laser grid, ring assignments, and ADC code-to-current scale.
    # Without monitor_nominal or model_nominal, monitor channels report codes without a current conversion scale.
    # nominal is always filtered through the same knowledge permissions.
    @classmethod
    def assembly_build(
        cls: type[ControllerSpec],  # cls = factory (1) - class constructed by this factory - type type[ControllerSpec]
        *,
        n_batch: int,  # n_batch = B (worlds) - number of independent simulated devices - type int scalar
        n_rings: int,  # n_rings = N (rings) - number of rings in each world - type int
        n_lines: int,  # n_lines = L (lines) - number of laser lines - type int
        tick_s: float,  # tick_s = dt (s) - one simulation tick - type float
        update_rate_hz: float,  # update_rate_hz = rate (Hz) - controller update rate, converted to whole ticks - type float
        hw: ChannelHardware | None = None,  # hw = hardware (mixed units) - converter and actuator settings used to define the channels - type ChannelHardware | None
        channels: Mapping[str, ChannelSpec] | None = None,  # channels = channels (1) - full channel table, or None for assembly_hardware_channels(hw, n_lines) - type Mapping[str, ChannelSpec] | None
        bind: Mapping[str, str] | None = None,  # bind = assignments (1) - explicit owner for selected actuator names - type Mapping[str, str] | None
        scenario_drives: Iterable[str] = (),  # scenario_drives = absolute (1) - actuators whose absolute command is set by the scenario - type Iterable[str]
        scenario_offsets: Iterable[str] = (),  # scenario_offsets = offsets (1) - actuators to which the scenario adds a disturbance - type Iterable[str]
        expose: Iterable[str] | None = None,  # expose = sensors (1) - readable sensor names, or None to expose every sensor - type Iterable[str] | None
        bus_order: Sequence[int] | None = None,  # bus_order = order (1) - ring indices along the light path, or None for index order - type Sequence[int] | None
        line_grid_hz: Sequence[float] | None = None,  # line_grid_hz = grid (Hz) - nominal laser line frequencies, kept only with line_grid knowledge - type Sequence[float] | None
        ring_to_line: Sequence[int] | None = None,  # ring_to_line = assignment (1) - laser line index of each ring, kept only with ring_to_line knowledge - type Sequence[int] | None
        knowledge: Iterable[str] = (),  # knowledge = permissions (1) - tokens that release nominal facts to the controller - type Iterable[str]
        nominal: object = None,  # nominal = design (mixed units) - nominal design to filter by the knowledge permissions, or None - type object
        schedule: str = "simultaneous",  # schedule = rule (1) - simultaneous or round_robin - type str
        on_out_of_range: str = "clip",  # on_out_of_range = policy (1) - clip or error for commands outside a channel range - type str
        phase_ticks: int = 0,  # phase_ticks = phase (ticks) - tick of the first controller update within one period - type int
        tick_jitter_s: float = 0.0,  # tick_jitter_s = jitter (s) - largest delay of a controller update, converted to whole ticks - type float
    ) -> "ControllerSpec":  # return = spec (mixed units) - checked interface description - type ControllerSpec
        # an omitted hardware description uses the default channel hardware.
        hw = ChannelHardware() if hw is None else hw
        # only the schedules listed in SCHEDULES are defined.
        if schedule not in SCHEDULES:
            raise ValueError(f"controller_interface.schedule = {schedule!r}: must be one of {SCHEDULES}")
        # only the policies listed in ON_OUT_OF_RANGE are defined.
        if on_out_of_range not in ON_OUT_OF_RANGE:
            raise ValueError(
                f"controller_interface.on_out_of_range = {on_out_of_range!r}: one of {ON_OUT_OF_RANGE}"
            )
        # every array dimension needs at least one entry.
        for dimension_name, dimension_size in (
            ("n_batch", n_batch),
            ("n_rings", n_rings),
            ("n_lines", n_lines),
        ):
            # a dimension below one cannot size a channel array.
            if int(dimension_size) < 1:
                raise ValueError(f"{dimension_name} must be >= 1, got {dimension_size}")
        # each timing requirement is (config key, value, unit kind) - check all against the same tick grid
        timing_requirements: list[tuple[str, float, str]] = [
            ("controller_interface.update_rate_hz", update_rate_hz, "hz"),
            ("controller_interface.tick_jitter_s", tick_jitter_s, "s"),
            ("ring.monitor.adc_rate_hz", hw.adc_rate_hz, "hz"),
            ("ring.monitor.adc_latency_s", hw.adc_latency_s, "s"),
            ("ring.heater.latency_s", hw.heater_latency_s, "s"),
            ("ring.bias_dac.latency_s", hw.bias_latency_s, "s"),
            ("datapath.error_count_period_s", hw.error_count_period_s, "s+"),
            ("datapath.error_count_latency_s", hw.error_count_latency_s, "s"),
        ]
        if hw.afe_type == "integrate_dump":  # the boxcar exists (and must be whole ticks) only for this AFE
            timing_requirements.append(
                ("ring.monitor.integration_window_s", hw.adc_integration_window_s, "s+")
            )
        # an optional heater update limit must also fit the tick grid.
        if hw.heater_update_rate_hz is not None:
            timing_requirements.append(("ring.heater.dac_max_update_hz", hw.heater_update_rate_hz, "hz"))
        # an optional bias update limit must also fit the tick grid.
        if hw.bias_update_rate_hz is not None:
            timing_requirements.append(("ring.bias_dac.update_rate_hz", hw.bias_update_rate_hz, "hz"))
        # heater readback timing is checked only when the readback exists.
        if hw.heater_readback_present:
            timing_requirements += [
                ("ring.heater.readback.rate_hz", hw.readback_rate_hz, "hz"),
                ("ring.heater.readback.latency_s", hw.readback_latency_s, "s"),
            ]
        # each temperature sensor adds its sample rate and latency.
        for sensor_index, sensor_hardware in enumerate(hw.temp_sensors):
            timing_requirements += [
                (f"temp_sensors[{sensor_index}].sample_rate_hz", sensor_hardware.rate_hz, "hz"),
                (f"temp_sensors[{sensor_index}].latency_s", sensor_hardware.latency_s, "s"),
            ]
        timing_ticks = validation_timing_table(timing_requirements, tick_s)  # config key -> whole ticks
        controller_period_ticks = timing_ticks["controller_interface.update_rate_hz"]
        # the first update must fall within one controller period.
        if not 0 <= int(phase_ticks) < controller_period_ticks:
            raise TimingError(
                f"controller phase {phase_ticks} ticks must be in 0..{controller_period_ticks - 1}"
            )
        edge_jitter_ticks = timing_ticks["controller_interface.tick_jitter_s"]
        # jitter at or above the period could reorder controller edges.
        if edge_jitter_ticks >= controller_period_ticks:
            raise TimingError(
                f"controller_interface.tick_jitter_s = {edge_jitter_ticks} ticks must be below the controller "
                f"period ({controller_period_ticks} ticks), or edges could reorder"
            )
        # with jitter J, two actual edges can be up to period + J ticks apart
        max_monitor_samples = helper_sample_capacity(
            controller_period_ticks + edge_jitter_ticks, timing_ticks["ring.monitor.adc_rate_hz"]
        )

        # filter design knowledge, resolve actuator ownership, then select exposed sensors
        all_channels = dict(assembly_hardware_channels(hw, n_lines=n_lines) if channels is None else channels)
        knowledge_tokens = tuple(knowledge)
        if not ({"monitor_nominal", "model_nominal"} & set(knowledge_tokens)):
            # ADC scale in A per code requires monitor_nominal or model_nominal - see mrm.control.calibration without this permission, the monitor channels carry codes only
            for channel_name in _ADC_SCALED_CHANNELS & set(all_channels):
                # only channels that still carry a conversion scale need replacing.
                if all_channels[channel_name].scale is not None:
                    all_channels[channel_name] = dataclasses.replace(
                        all_channels[channel_name], scale=None, offset=None, phys_unit=None
                    )
        bindings = assembly_actuator_owners(
            all_channels, bind, scenario_drives=scenario_drives, scenario_offsets=scenario_offsets
        )
        # None exposes every sensor channel.
        expose_set = None if expose is None else set(expose)
        # check the requested names against the declared sensors.
        if expose_set is not None:
            # a requested name outside the sensor channels is unknown.
            unknown_channels = expose_set - {
                channel_name
                for channel_name, channel_spec in all_channels.items()
                if channel_spec.kind == "sensor"
            }
            # report all unknown names together.
            if unknown_channels:
                raise ChannelError(
                    f"controller_interface.expose: unknown sensor channels {sorted(unknown_channels)}"
                )
            # expose each sample block's count so the controller can identify its valid entries
            expose_set |= {
                all_channels[channel_name].count_channel
                for channel_name in list(expose_set)
                if all_channels[channel_name].agg == "block"
            }
        spec_channels = {
            channel_name: channel_spec
            for channel_name, channel_spec in all_channels.items()
            if (channel_spec.kind == "sensor" and (expose_set is None or channel_name in expose_set))
            or (channel_spec.kind == "actuator" and bindings[channel_name] == "controller")
        }
        channel_dimensions = {
            "B": int(n_batch),
            "N": int(n_rings),
            "L": int(n_lines),
            "M": max_monitor_samples,
            "S": len(hw.temp_sensors),
        }
        sensor_channel_ids, actuator_channel_ids = assembly_channel_ids(
            all_channels
        )  # assign IDs from the full set - expose never renumbers a channel
        array_layout = assembly_packet_layout(
            spec_channels,
            channel_dimensions,
            bindings,
            obs_ids=sensor_channel_ids,
            act_ids=actuator_channel_ids,
        )

        # converter facts
        # heater DAC width, code limits, latency and optional update period.
        heater_dac_facts = DacFacts(
            bits=hw.heater_dac_bits,
            code_min=int(hw.heater_code_min),
            code_max=int(hw.helper_max_heater_code),
            latency_ticks=timing_ticks["ring.heater.latency_s"],
            update_period_ticks=timing_ticks.get("ring.heater.dac_max_update_hz"),
        )
        # the bias DAC spans every code of its width, with its nominal output range in volts.
        bias_dac_facts = DacFacts(
            bits=hw.bias_dac_bits,
            code_min=0,
            code_max=(1 << hw.bias_dac_bits) - 1,
            latency_ticks=timing_ticks["ring.bias_dac.latency_s"],
            update_period_ticks=timing_ticks.get("ring.bias_dac.update_rate_hz"),
            phys_min=hw.bias_v_min_v,
            phys_max=hw.bias_v_max_v,
            phys_unit="V",
        )
        # the monitor ADC full scale is 2**bits - 1, and the window is zero without integrate_dump.
        monitor_adc_facts = AdcFacts(
            bits=hw.adc_bits,
            full_scale_codes=(1 << hw.adc_bits) - 1,
            rate_hz=float(hw.adc_rate_hz),
            period_ticks=timing_ticks["ring.monitor.adc_rate_hz"],
            latency_ticks=timing_ticks["ring.monitor.adc_latency_s"],
            integration_window_ticks=timing_ticks.get("ring.monitor.integration_window_s", 0),
            afe_type=hw.afe_type,
            channels_per_adc=int(hw.adc_channels_per_adc),
            pga_gains=tuple(hw.pga_gains),
        )
        # each temperature sensor keeps its conversion scale, site and timing in ticks.
        temperature_sensor_facts = tuple(
            TempSensorFacts(
                name=sensor_hardware.name,
                channel=f"temp.{sensor_hardware.name}",
                bits=sensor_hardware.bits,
                lsb_k=sensor_hardware.lsb_k,
                offset_c=sensor_hardware.offset_c,
                rate_hz=float(sensor_hardware.rate_hz),
                period_ticks=timing_ticks[f"temp_sensors[{sensor_index}].sample_rate_hz"],
                latency_ticks=timing_ticks[f"temp_sensors[{sensor_index}].latency_s"],
                site=sensor_hardware.site,
                type=sensor_hardware.type,
            )
            for sensor_index, sensor_hardware in enumerate(hw.temp_sensors)
        )
        heater_readback_facts = None
        # readback facts exist only when the heater readback is present.
        if hw.heater_readback_present:
            heater_readback_facts = (
                ("adc_bits", hw.readback_adc_bits),
                ("v_full_scale_v", hw.readback_v_full_scale_v),
                ("i_full_scale_a", hw.readback_i_full_scale_a),
                ("period_ticks", timing_ticks["ring.heater.readback.rate_hz"]),
                ("latency_ticks", timing_ticks["ring.heater.readback.latency_s"]),
            )

        # bus order, and the nominal grid and assignment that the knowledge releases
        ordered_ring_indices = (
            tuple(range(int(n_rings))) if bus_order is None else tuple(int(entry) for entry in bus_order)
        )
        # bus_order must list every ring exactly once.
        if sorted(ordered_ring_indices) != list(range(int(n_rings))):
            raise ValueError(
                f"bus_order {ordered_ring_indices} must be a permutation of 0..{int(n_rings) - 1}"
            )
        # the grid is kept only when it is supplied and line_grid knowledge permits it.
        kept_grid = (
            tuple(float(entry) for entry in line_grid_hz)
            if (line_grid_hz is not None and "line_grid" in knowledge_tokens)
            else None
        )
        # a kept grid needs one frequency per laser line.
        if kept_grid is not None and len(kept_grid) != int(n_lines):
            raise ValueError(f"line_grid_hz has {len(kept_grid)} entries for L = {n_lines}")
        # the assignment is kept only when it is supplied and ring_to_line knowledge permits it.
        kept_ring_to_line = (
            tuple(int(entry) for entry in ring_to_line)
            if (ring_to_line is not None and "ring_to_line" in knowledge_tokens)
            else None
        )
        # a kept assignment needs one valid line index per ring.
        if kept_ring_to_line is not None and (
            len(kept_ring_to_line) != int(n_rings)
            or not all(0 <= entry < int(n_lines) for entry in kept_ring_to_line)
        ):
            raise ValueError(
                f"ring_to_line {kept_ring_to_line} must hold N = {n_rings} line indices in "
                f"0..{int(n_lines) - 1}"
            )
        # assemble the interface with whole-tick timing and the filtered channels.
        return cls(
            n_batch=int(n_batch),
            n_rings=int(n_rings),
            n_lines=int(n_lines),
            tick_s=float(tick_s),
            period_ticks=controller_period_ticks,
            phase_ticks=int(phase_ticks),
            samples_per_step=max_monitor_samples,
            adc=monitor_adc_facts,
            heater_dac=heater_dac_facts,
            bias_dac=bias_dac_facts,
            temp_sensors=temperature_sensor_facts,
            channels=spec_channels,
            bindings=bindings,
            layout=array_layout,
            bus_order=ordered_ring_indices,
            line_grid_hz=kept_grid,
            ring_to_line=kept_ring_to_line,
            knowledge=knowledge_tokens,
            nominal=nominal,
            schedule=schedule,
            on_out_of_range=on_out_of_range,
            heater_readback=heater_readback_facts,
            error_count_period_ticks=timing_ticks["datapath.error_count_period_s"],
            tick_jitter_ticks=edge_jitter_ticks,
        )

    # build the interface from a model configuration.
    # read hardware settings, simulation timing, channel ownership, permitted knowledge, and controller scheduling.
    # cfg can be a Config object or a mapping - wrapped {value: ...} settings are unwrapped.
    # use SI conversion when cfg provides it.
    # expose overrides the configured sensor list.
    # scenario_drives and scenario_offsets identify actuators set or offset by the scenario.
    # line_grid_hz overrides the configured nominal grid.
    # the grid and ring assignments are still withheld unless knowledge permits them.
    # nominal is the nominal design, never a randomly sampled world.
    @classmethod
    def assembly_from_config(
        cls: type[ControllerSpec],  # cls = factory (1) - class constructed by this factory - type type[ControllerSpec]
        cfg: object,  # cfg = design (mixed units) - Config object or mapping of configuration settings - type object
        *,
        n_batch: int,  # n_batch = B (worlds) - number of independent simulated devices - type int scalar
        nominal: object = None,  # nominal = design (mixed units) - nominal design, never a randomly sampled world, or None - type object
        scenario_drives: Iterable[str] = (),  # scenario_drives = absolute (1) - actuators whose absolute command is set by the scenario - type Iterable[str]
        scenario_offsets: Iterable[str] = (),  # scenario_offsets = offsets (1) - actuators to which the scenario adds a disturbance - type Iterable[str]
        expose: Iterable[str] | None = None,  # expose = sensors (1) - readable sensor names overriding controller_interface.expose, or None - type Iterable[str] | None
        line_grid_hz: Sequence[float] | None = None,  # line_grid_hz = grid (Hz) - laser line frequencies overriding the configured nominal grid, or None - type Sequence[float] | None
    ) -> "ControllerSpec":  # return = spec (mixed units) - checked interface description for this configuration - type ControllerSpec

        hardware = ChannelHardware.assembly_channel_hardware(cfg)
        n_rings = int(_helper_config_value(cfg, "array.n_rings"))
        n_lines = getattr(cfg, "n_lines", None)
        # without a Config attribute, count the configured lines or read channel_plan.n_lines.
        if n_lines is None:
            lines = _helper_config_value(cfg, "channel_plan.lines")
            # an explicit line list sets the count, otherwise n_lines defaults to one.
            n_lines = len(lines) if lines else int(_helper_config_value(cfg, "channel_plan.n_lines", 1))
        actuator_bindings = {}
        # read an explicit owner for each hardware actuator from controller_interface.bind.
        for channel_name in assembly_hardware_channels(hardware, n_lines=int(n_lines)):
            actuator_owner = _helper_config_value(cfg, f"controller_interface.bind.{channel_name}")
            # only a string value names an owner.
            if isinstance(actuator_owner, str):
                actuator_bindings[channel_name] = actuator_owner
        # without an override, derive the nominal grid from the configuration.
        if line_grid_hz is None:
            line_grid_hz = helper_nominal_line_grid_hz(cfg, int(n_lines))
        # a getter in SI units is used when the configuration provides one.
        supports_si_units = callable(helper_design_getter(cfg, si=True))
        # read the controller rate in Hz through the SI getter when it is available.
        controller_rate_hz = (
            helper_design_getter(cfg, si=True)("controller_interface.update_rate_hz", None)
            if supports_si_units
            else _helper_config_value(cfg, "controller_interface.update_rate_hz")
        )
        # read the plant tick in seconds the same way.
        plant_tick_s = (
            helper_design_getter(cfg, si=True)("sim.dt_plant_s", None) if supports_si_units else _helper_config_value(cfg, "sim.dt_plant_s")
        )
        # read the edge jitter in seconds the same way.
        edge_jitter_s = (
            helper_design_getter(cfg, si=True)("controller_interface.tick_jitter_s", None)
            if supports_si_units
            else _helper_config_value(cfg, "controller_interface.tick_jitter_s")
        )
        # both the plant tick and the controller rate are required.
        if controller_rate_hz is None or plant_tick_s is None:
            raise ValueError("config needs sim.dt_plant_s and controller_interface.update_rate_hz")
        # match mrm.params.realize - an omitted ring_to_line maps ring n to line n
        ring_to_line = _helper_config_value(cfg, "channel_plan.ring_to_line")
        # substitute the identity assignment when none is configured.
        ring_to_line = list(range(n_rings)) if ring_to_line is None else ring_to_line
        # without an override, read the configured sensor list.
        if expose is None:
            # None exposes every sensor channel - build() rejects unknown names
            expose = _helper_config_value(cfg, "controller_interface.expose")
            # a single sensor name is wrapped as a list.
            if isinstance(expose, str):
                expose = [expose]
        return cls.assembly_build(
            n_batch=n_batch,
            n_rings=n_rings,
            n_lines=int(n_lines),
            tick_s=float(plant_tick_s),
            update_rate_hz=float(controller_rate_hz),
            hw=hardware,
            bind=actuator_bindings,
            scenario_drives=scenario_drives,
            scenario_offsets=scenario_offsets,
            expose=expose,
            bus_order=_helper_config_value(cfg, "array.bus_order"),
            line_grid_hz=line_grid_hz,
            ring_to_line=ring_to_line,
            knowledge=tuple(_helper_config_value(cfg, "controller_interface.knowledge", ())),
            nominal=nominal,
            schedule=_helper_config_value(cfg, "controller_interface.schedule", "simultaneous"),
            on_out_of_range=_helper_config_value(cfg, "controller_interface.on_out_of_range", "clip"),
            tick_jitter_s=float(edge_jitter_s or 0.0),
        )

    # Copy this interface for a different update interval and phase.
    # recalculate sample capacity and array layout - keep channel IDs.
    # CompositeController uses this to give each child its own timing.
    def assembly_with_period(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
        period_ticks: int,  # period_ticks = period (ticks) - new controller update interval - type int
        phase_ticks: int = 0,  # phase_ticks = phase (ticks) - tick of the first update within the new period - type int
    ) -> "ControllerSpec":  # return = spec (mixed units) - copy with the new period, phase, sample capacity and layout - type ControllerSpec
        period_ticks = int(period_ticks)
        # a period must last at least one tick.
        if period_ticks < 1:
            raise TimingError(f"controller period must be >= 1 tick, got {period_ticks}")
        # a phase cannot precede tick zero.
        if int(phase_ticks) < 0:
            raise TimingError(f"controller phase must be >= 0 ticks, got {phase_ticks}")
        # jitter at or above the period could reorder controller edges.
        if self.tick_jitter_ticks >= period_ticks:
            raise TimingError(
                f"tick jitter {self.tick_jitter_ticks} ticks must be below the period {period_ticks}"
            )
        # with jitter J, two actual edges can be up to period + J ticks apart.
        max_monitor_samples = helper_sample_capacity(period_ticks + self.tick_jitter_ticks, self.adc.period_ticks)
        channel_dimensions = dict(self.helper_dimensions, M=max_monitor_samples)
        # rebuild the layout for the new M while keeping every channel ID.
        layout = assembly_packet_layout(
            self.channels,
            channel_dimensions,
            self.bindings,
            obs_ids={channel_field.name: channel_field.ch_id for channel_field in self.layout.obs},
            act_ids={channel_field.name: channel_field.ch_id for channel_field in self.layout.act},
        )
        return dataclasses.replace(
            self,
            period_ticks=period_ticks,
            phase_ticks=int(phase_ticks),
            samples_per_step=max_monitor_samples,
            layout=layout,
        )

    # return a serializable description of this interface, including the filtered nominal design.
    def packing_spec_dict(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> dict:  # return = description (mixed units) - field names mapped to plain values for JSON encoding - type dict
        serialized_spec = {}
        # serialize each dataclass field by its kind.
        for field in dataclasses.fields(self):
            field_value = getattr(self, field.name)
            # the nominal design is reduced to its fingerprint or a plain form.
            if field.name == "nominal":
                serialized_spec[field.name] = _helper_serialize_nominal_design(field_value)
            # channel specs become dictionaries keyed by channel name.
            elif field.name == "channels":
                serialized_spec[field.name] = {
                    channel_name: dataclasses.asdict(channel_spec)
                    for channel_name, channel_spec in field_value.items()
                }
            # the layout is stored as its row table.
            elif field.name == "layout":
                serialized_spec[field.name] = field_value.packing_layout_rows()
            # converter facts and other dataclasses become dictionaries.
            elif dataclasses.is_dataclass(field_value):
                serialized_spec[field.name] = dataclasses.asdict(field_value)
            # the temperature sensor facts become a list of dictionaries.
            elif field.name == "temp_sensors":
                serialized_spec[field.name] = [
                    dataclasses.asdict(sensor_facts) for sensor_facts in field_value
                ]
            else:
                # other fields are stored as they are.
                serialized_spec[field.name] = field_value
        return serialized_spec

    # return a 16-character SHA-256 identifier for this interface.
    # it describes permitted interface facts, so it must not change with random seeds or device draws.
    def helper_spec_fingerprint(
        self: ControllerSpec,  # self = interface (mixed units) - declared channels, converter limits and sampling schedule - type ControllerSpec
    ) -> str:  # return = fingerprint (1) - first 16 hexadecimal digits of the SHA-256 of the sorted JSON description - type str
        serialized_spec = json.dumps(self.packing_spec_dict(), sort_keys=True, default=_helper_serialize_json_value)
        return hashlib.sha256(serialized_spec.encode()).hexdigest()[:16]


# JSON form of the NumPy scalars, arrays and sets in a spec (else the repr).
def _helper_serialize_json_value(
    value: object,  # value = item (mixed units) - value the standard JSON encoder cannot serialize - type object
) -> int | float | list | str:  # return = encoded (mixed units) - native integer, float or list, or the repr of any other value - type int | float | list | str
    # NumPy integers become Python integers.
    if isinstance(value, (np.integer,)):
        return int(value)
    # NumPy floats become Python floats.
    if isinstance(value, (np.floating,)):
        return float(value)
    # arrays become nested lists.
    if isinstance(value, np.ndarray):
        return value.tolist()
    # sets and tuples become lists.
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return repr(value)


# read a dotted configuration key in its declared units and unwrap an annotated value leaf.
def _helper_config_value(
    cfg: object,  # cfg = design (mixed units) - nominal configuration exposing the model key getter - type object
    key: str,  # key = path (1) - dotted configuration field to look up - type str
    default: object = None,  # default = fallback (field units) - value used when the field is missing or null - type object
) -> object:  # return = value (field units) - unwrapped setting or supplied fallback - type object
    value = helper_design_getter(cfg)(key, None)
    # annotated leaves store the setting alongside its units and provenance.
    if isinstance(value, Mapping) and "value" in value:
        value = value["value"]
    # explicit null has the same meaning as an absent setting for controller construction.
    return default if value is None else value


# read nominal laser frequencies in Hz without building a sampled device.
# use channel_plan.lines when supplied.
# Otherwise, place n_lines frequencies symmetrically around center_thz, spaced by spacing_ghz.
# return None if neither description is available.
# cfg can be a Config or a mapping in configuration units.
# this repeats the static grid rule so the controller API does not need to import the device realization code.
def helper_nominal_line_grid_hz(
    cfg: object,  # cfg = design (mixed units) - Config object or mapping in configuration units - type object
    n_lines: int,  # n_lines = L (lines) - number of laser lines on the symmetric grid - type int
) -> list[float] | None:  # return = grid (Hz) - nominal frequency of each laser line, or None when neither description exists - type list[float] | None
    from mrm.params.units import helper_to_si

    lines = _helper_config_value(cfg, "channel_plan.lines")
    # an explicit line list gives each frequency directly.
    if lines:
        line_frequencies_hz = []
        # convert each configured line frequency from THz to Hz.
        for line_config in lines:
            frequency_thz = line_config.get("freq_thz")
            # a frequency can be an annotated leaf holding its value.
            frequency_thz = (
                frequency_thz.get("value") if isinstance(frequency_thz, Mapping) else frequency_thz
            )
            line_frequencies_hz.append(float(helper_to_si("freq_thz", frequency_thz)))
        # the explicit list takes precedence over the symmetric grid.
        return line_frequencies_hz
    center_frequency_thz, line_spacing_ghz = (
        _helper_config_value(cfg, "channel_plan.center_thz"),
        _helper_config_value(cfg, "channel_plan.spacing_ghz"),
    )
    # the symmetric grid needs both its center and its spacing.
    if center_frequency_thz is None or line_spacing_ghz is None:
        return None
    center_frequency_hz, line_spacing_hz = (
        float(helper_to_si("channel_plan.center_thz", center_frequency_thz)),
        float(helper_to_si("channel_plan.spacing_ghz", line_spacing_ghz)),
    )
    # line k sits (k - (L - 1)/2) spacings from the center, so the grid is symmetric about it.
    return [
        center_frequency_hz + (line_index - (n_lines - 1) / 2.0) * line_spacing_hz
        for line_index in range(int(n_lines))
    ]


# the nominal design in the canonical spec content - its fingerprint, its to_dict, a dict, or its repr.
def _helper_serialize_nominal_design(
    nominal_design: object,  # nominal_design = design (mixed units) - knowledge-filtered nominal design, or None - type object
) -> object:  # return = description (mixed units) - None, a fingerprint mapping, the design's to_dict, a dict copy or its repr - type object
    # no nominal design serializes as None.
    if nominal_design is None:
        return None
    identity = helper_design_fingerprint(nominal_design)
    # a design with a fingerprint is identified by it alone.
    if identity is not None:
        return {"fingerprint": identity}
    # otherwise use the design's own dictionary form.
    if hasattr(nominal_design, "to_dict") and callable(nominal_design.to_dict):
        return nominal_design.to_dict()
    # a mapping is copied as a plain dict.
    if isinstance(nominal_design, Mapping):
        return dict(nominal_design)
    return repr(nominal_design)
