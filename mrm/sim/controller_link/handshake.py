# Negotiate the controller layout and deliver observations and commands.
from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from mrm.control.api import ActionValidator, ControllerSpec, Observation
from mrm.sim.controller_link.header import (
    assembly_framed_spec,
)
from mrm.sim.controller_link.transport import (
    Transport,
    _io_read_expected_frame,
    _io_send_error_frame,
    io_read_frame,
    io_write_frame,
)
from mrm.sim.controller_link.wire import (
    _HEADER,
    _HELLO_FIXED,
    _KIND_NAME,
    _READY,
    KIND,
    MAGIC,
    PROTOCOL_VERSION,
    BridgeError,
    FrameLayout,
)


# handshake
# the content of the HELLO frame (byte layout — `_HELLO_FIXED`, then the layout JSON).
@dataclass(frozen=True)
class Hello:
    layout_fingerprint: str
    spec_fingerprint: str
    profile: str
    n_batch: int
    n_rings: int
    n_lines: int
    n_temp: int
    samples_per_step: int
    period_ticks: int
    obs_record_bytes: int
    act_record_bytes: int
    obs_payload_bytes: int
    act_payload_bytes: int
    latency_ticks: int
    tick_s: float
    layout: dict

    # the HELLO payload.
    def packing_hello_payload(
        self: Hello,  # self = hello (mixed units) - handshake fields sent by the plant - type Hello
    ) -> bytes:  # return = payload (bytes) - fixed HELLO fields followed by the layout JSON - type bytes
        layout_json = json.dumps(self.layout, sort_keys=True).encode()
        # the fixed fields end with the length of the layout JSON, and the layout JSON follows them.
        return _HELLO_FIXED.pack(self.layout_fingerprint.encode(), self.spec_fingerprint.encode(),
                           self.profile.encode()[:16], self.n_batch, self.n_rings, self.n_lines, self.n_temp,
                           self.samples_per_step, self.period_ticks, self.obs_record_bytes, self.act_record_bytes,
                           self.obs_payload_bytes, self.act_payload_bytes, self.latency_ticks, self.tick_s,
                           len(layout_json)) + layout_json

    # a Hello from a HELLO payload.
    @classmethod
    def packing_unpack_hello(
        cls: type[Hello],  # cls = record (1) - handshake type to construct - type type[Hello]
        payload: bytes,  # payload = payload (bytes) - body of a received HELLO frame - type bytes
    ) -> "Hello":  # return = hello (mixed units) - handshake fields and decoded layout description - type Hello
        # a payload shorter than the fixed fields cannot hold a HELLO.
        if len(payload) < _HELLO_FIXED.size:
            raise BridgeError("HELLO frame too short")
        fields = _HELLO_FIXED.unpack_from(payload, 0)
        layout_json = payload[_HELLO_FIXED.size:_HELLO_FIXED.size + fields[-1]]      # fields[-1] - length of the layout JSON
        # the layout JSON must be present at its declared length.
        if len(layout_json) != fields[-1]:
            raise BridgeError("HELLO frame truncated")
        return cls(_helper_padded_ascii_text(fields[0]), _helper_padded_ascii_text(fields[1]), _helper_padded_ascii_text(fields[2]), *fields[3:13], fields[13], fields[14],
            json.loads(layout_json))


# the text of a zero-padded ASCII field.
def _helper_padded_ascii_text(
    b: bytes,  # b = field (bytes) - fixed-width ASCII field padded with zero bytes - type bytes
) -> str:  # return = text (1) - field text without its zero padding - type str
    return b.rstrip(b"\0").decode()


# the HELLO that the plant sends for `spec` and `layout`.
def _assembly_hello(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    layout: FrameLayout,  # layout = frame (bytes) - wire layout of the observation and action records - type FrameLayout
    latency_ticks: int,  # latency_ticks = latency (ticks) - controller latency that the plant declares in HELLO - type int scalar
) -> Hello:  # return = hello (mixed units) - handshake fields for this interface and frame layout - type Hello
    # HELLO carries both fingerprints, the interface sizes and timing, the record sizes and the layout description.
    return Hello(layout.helper_layout_fingerprint(), spec.helper_spec_fingerprint(), layout.profile, spec.n_batch, spec.n_rings, spec.n_lines,
                 len(spec.temp_sensors), spec.samples_per_step, spec.period_ticks, layout.obs_record_bytes,
                 layout.act_record_bytes, layout.packing_obs_payload_bytes, layout.packing_act_payload_bytes, int(latency_ticks),
                 float(spec.tick_s), layout.packing_layout_description())


# plant side
# runner-facing controller that exchanges one OBS/ACT pair per edge.
# declare the peer's latency_ticks before the run.
# reset verifies the handshake.
# step waits for an action with the same tick.
# use a context manager to send BYE and close the transport at the end.
# stats count steps and resets and measure encoding, decoding, total round-trip, and maximum round-trip time in seconds.
# round trips include peer work and transport.
# `keep_times` retains individual round-trip samples.
class BridgeController:
    truth_fed = False

    # store the transport and frame choices; the handshake happens at reset.
    def __init__(
        self: BridgeController,  # self = bridge (mixed units) - plant-side controller that exchanges frames with an external peer - type BridgeController
        transport: Transport,  # transport = stream (bytes) - connection to the external controller - type Transport
        *,
        latency_ticks: int = 0,  # latency_ticks = latency (ticks) - computation delay that the external controller must declare in READY - type int scalar
        profile: str = "full",  # profile = profile (1) - frame profile, full or minimal, used when no channel list is given - type str
        sensors: Sequence[str] | None = None,  # sensors = names (1) - sensor channels of a custom frame, or None to use the profile - type Sequence[str] | None
        actuators: Sequence[str] | None = None,  # actuators = names (1) - actuator channels of a custom frame, or None to use the profile - type Sequence[str] | None
        name: str = "bridge",  # name = label (1) - name of this plant-side controller - type str
        keep_times: bool = False,  # keep_times = record (1) - keep each round-trip time in rt_samples - type bool
    ) -> None:  # return = None - store the settings without exchanging any frame - type None
        self.transport = transport
        self.latency_ticks = int(latency_ticks)
        self.profile = profile
        # None keeps profile selection, while an explicit sequence is copied into a list.
        self._sensors = None if sensors is None else list(sensors)
        # the actuator list follows the same rule.
        self._actuators = None if actuators is None else list(actuators)
        self.name = name
        # the layout, interface and peer name are unknown until reset completes the handshake.
        self.layout: FrameLayout | None = None
        self.spec: ControllerSpec | None = None
        self.remote_name: str | None = None
        self.stats = {"steps": 0, "resets": 0, "rt_s": 0.0, "rt_max_s": 0.0, "encode_s": 0.0, "decode_s": 0.0}
        # individual round-trip samples are kept only when requested.
        self.rt_samples: list[float] | None = [] if keep_times else None
        self._closed = False

    # build the frame layout for `spec`, send HELLO and check the external side's READY.
    def reset(
        self: BridgeController,  # self = bridge (mixed units) - plant-side controller that exchanges frames with an external peer - type BridgeController
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> None:  # return = None - both peers agree on the frame layout and latency - type None
        # a closed bridge has no transport for a new handshake.
        if self._closed:
            raise BridgeError("bridge already closed")
        # offer this layout in HELLO and wait for the peer's READY.
        layout = FrameLayout.assembly_from_spec(spec, self.profile, sensors=self._sensors, actuators=self._actuators)
        hello = _assembly_hello(spec, layout, self.latency_ticks)
        io_write_frame(self.transport, KIND["HELLO"], hello.packing_hello_payload())
        payload = _io_read_expected_frame(self.transport, "READY")
        # a payload shorter than the fixed fields cannot hold a READY.
        if len(payload) < _READY.size:
            raise BridgeError("READY frame too short")
        remote_fingerprint, remote_latency, _flags, remote_name = _READY.unpack_from(payload, 0)
        remote_fingerprint = remote_fingerprint.rstrip(b"\0").decode()
        # both peers must build the same frame layout.
        if remote_fingerprint != layout.helper_layout_fingerprint():
            raise BridgeError(f"external controller built frame layout {remote_fingerprint}, the plant {layout.helper_layout_fingerprint()}")
        # the plant's controller pipeline is sized from the declared latency.
        if int(remote_latency) != self.latency_ticks:
            raise BridgeError(f"external controller latency_ticks = {remote_latency}, BridgeController was built with "
                              f"{self.latency_ticks} (the plant's controller pipeline is sized from it)")
        # keep the accepted peer name, layout and interface for the following steps.
        self.remote_name = remote_name.rstrip(b"\0").decode()
        self.layout, self.spec = layout, spec
        self.stats["resets"] += 1

    # send the OBS frame of this edge and return the actions of the external controller's ACT frame.
    # axes - B = simulated worlds.
    def step(
        self: BridgeController,  # self = bridge (mixed units) - plant-side controller that exchanges frames with an external peer - type BridgeController
        obs: Observation,  # obs = sample (mixed units) - released sensor readings, new-sample flags and active rings at this controller edge - type Observation
    ) -> dict[str, np.ndarray]:  # return = commands (codes) - actions written by the external controller in their channel dtypes, each shape (B, ...) followed by the channel's own axes - type dict[str, np.ndarray]
        layout = self.layout
        # reset builds the frame layout, so a step before it has no frame format.
        if layout is None:
            raise RuntimeError("BridgeController: call reset(spec) first")
        # time encoding, the round trip and decoding separately.
        t0 = time.perf_counter()
        payload = layout.packing_encode_obs(obs.tick, obs.sensors, obs.new)
        header = _HEADER.pack(MAGIC, PROTOCOL_VERSION, KIND["OBS"], len(payload))
        t1 = time.perf_counter()
        # send the header and payload in one write, then wait for the peer's ACT.
        self.transport.send(header + payload)
        act_payload = _io_read_expected_frame(self.transport, "ACT")
        t2 = time.perf_counter()
        tick, _mask, actions = layout.packing_decode_act(act_payload)
        # each ACT must echo the tick of its OBS.
        if tick != obs.tick:
            raise BridgeError(f"lockstep lost: ACT for tick {tick}, OBS was tick {obs.tick}")
        t3 = time.perf_counter()
        # accumulate the encode, round-trip and decode times in seconds and the largest round trip.
        stats = self.stats
        stats["steps"] += 1
        stats["encode_s"] += t1 - t0
        stats["rt_s"] += t2 - t1
        stats["rt_max_s"] = max(stats["rt_max_s"], t2 - t1)
        stats["decode_s"] += t3 - t2
        # individual round-trip samples exist only when keep_times was set.
        if self.rt_samples is not None:
            # keep this step's round-trip time in seconds.
            self.rt_samples.append(t2 - t1)
        return actions

    # mean wall time of one round trip (OBS write to ACT read), us.
    @property
    def helper_mean_round_trip_us(
        self: BridgeController,  # self = bridge (mixed units) - plant-side controller that exchanges frames with an external peer - type BridgeController
    ) -> float:  # return = mean round trip (us) - mean wall time from OBS write to ACT read - type float
        # convert seconds to microseconds, and divide by at least one step so no step gives zero.
        return 1e6 * self.stats["rt_s"] / max(1, self.stats["steps"])

    # send BYE and close the transport (waits for a spawned process).
    def close(
        self: BridgeController,  # self = bridge (mixed units) - plant-side controller that exchanges frames with an external peer - type BridgeController
    ) -> None:  # return = None - the peer was told to stop and the transport is closed - type None
        # a repeated close has nothing left to send or release.
        if self._closed:
            return
        self._closed = True
        # a lost peer cannot receive BYE, and the transport must still close.
        try:
            io_write_frame(self.transport, KIND["BYE"])
        except (BridgeError, OSError):  # ignore the lost peer and continue closing.
            pass
        self.transport.close()

    # return this bridge so a with block sends BYE and closes it on exit.
    def __enter__(
        self: BridgeController,  # self = bridge (mixed units) - plant-side controller that exchanges frames with an external peer - type BridgeController
    ) -> BridgeController:  # return = bridge (mixed units) - this same bridge for the with block - type BridgeController
        return self

    # send BYE and close the transport when the with block ends, including on an exception.
    def __exit__(
        self: BridgeController,  # self = bridge (mixed units) - plant-side controller that exchanges frames with an external peer - type BridgeController
        *exc: object,  # exc = exception (1) - exception type, value and traceback leaving the with block, each None on a normal exit - type object
    ) -> None:  # return = None - the bridge is closed and any exception propagates - type None
        self.close()


# controller side
# refuse a controller whose behaviour the edge frame cannot carry (raises BridgeError).
def _validation_bridgeable_controller(
    controller: Any,  # controller = controller (1) - controller instance to be served over the bridge - type Any
) -> None:  # return = None - the controller can run behind the bridge, otherwise BridgeError is raised - type None
    from mrm.control.api import helper_controller_fast_kernel
    # Truth never crosses the bridge, so a truth-fed controller cannot run behind it.
    if getattr(controller, "truth_fed", False):
        raise BridgeError(f"{getattr(controller, 'name', controller)!r} is Truth-fed (the oracle): Truth never "
                          f"crosses the bridge")
    # a fast kernel's per-sample inputs and offsets are not in the edge frame.
    if helper_controller_fast_kernel(controller) is not None:
        raise BridgeError(f"{getattr(controller, 'name', controller)!r} has a fast_kernel: its per-sample inputs and "
                          f"offsets are not in the edge frame, so a bridged run would silently drop it; "
                          f"run it in-process")


# actuators whose plant register starts at a warm-start code instead of the channel init (mrm.plant.plant reset — the heater and bias DAC registers).
# the other controller-bound actuators start at `ChannelSpec.init`.
def _helper_warm_start_registers() -> frozenset:  # return = names (1) - actuator channel names whose plant register starts at a warm-start code - type frozenset
    from mrm.plant.io import DST_BIAS, DST_HEATER, DST_NAMES
    return frozenset(n for n, d in DST_NAMES.items() if d in (DST_HEATER, DST_BIAS))


# run the external controller endpoint until BYE, EOF, or max_steps.
# each HELLO rebuilds and verifies the layout, then resets the controller.
# restrict its visible sensors to the frame while retaining channel IDs.
# reject truth-fed controllers and fast per-sample kernels.
# decode OBS, run the controller, validate actions, and send ACT for the same tick.
# clip a compiled controller's held command as in the runner.
# unframed actions must equal the known plant register and stay unchanged.
# a warm-start heater or bias register needs readback if that actuator is written unframed.
# report errors to the plant before raising them locally.
# return counts, control step time, and external saturation counts.
# the plant-side validator sees the already validated commands, so its saturation count remains zero.
def io_serve_controller(
    controller: Any,  # controller = controller (1) - Python or compiled controller to run behind the bridge - type Any
    spec: ControllerSpec,  # spec = spec (mixed units) - interface built from the same config, scenario and batch as the plant's - type ControllerSpec
    transport: Transport,  # transport = stream (bytes) - connection to the plant - type Transport
    *,
    max_steps: int | None = None,  # max_steps = limit (steps) - stop after this many ACT frames, or None to run until BYE or end of stream - type int | None
) -> dict:  # return = stats (mixed units) - step and reset counts, controller step time step_s in seconds and per-actuator saturation counts - type dict
    from mrm.control.api import CompiledController
    from mrm.sim.vectors import helper_clip_held_command, validation_hidden_warm_start_registers
    stats = {"steps": 0, "resets": 0, "step_s": 0.0, "saturation_counts": {}}
    # the layout, framed interface and validator are set at each HELLO.
    layout: FrameLayout | None = None
    framed_spec = spec                      # spec with only the framed sensors exposed (set at each HELLO)
    validator: ActionValidator | None = None
    unframed: dict[str, np.ndarray] = {}    # actions written outside the frame - their value at the first write
    warm_registers = _helper_warm_start_registers()
    compiled = isinstance(controller, CompiledController)
    # report any failure to the plant before raising it locally.
    try:
        # serve frames until BYE, the end of the stream or max_steps.
        while True:
            frame = io_read_frame(transport, eof_ok=True)
            if frame is None:                               # the plant closed the stream at a frame boundary
                break
            kind, payload = frame
            # BYE ends the exchange.
            if kind == KIND["BYE"]:
                break
            # each HELLO rebuilds and verifies the layout, then resets the controller.
            if kind == KIND["HELLO"]:
                hello = Hello.packing_unpack_hello(payload)
                # both peers must build the interface from the same config, scenario and batch.
                if hello.spec_fingerprint != spec.helper_spec_fingerprint():
                    raise BridgeError(f"plant ControllerSpec {hello.spec_fingerprint} != this side's "
                                      f"{spec.helper_spec_fingerprint()}: build both from the same config, scenario and batch")
                # a custom frame names its channels in the layout description, while a named profile selects them.
                layout = FrameLayout.assembly_from_spec(spec, sensors=hello.layout["sensors"],
                                               actuators=hello.layout["actuators"]) \
                    if hello.profile == "custom" else FrameLayout.assembly_from_spec(spec, hello.profile)
                # both peers must build the same frame layout.
                if layout.helper_layout_fingerprint() != hello.layout_fingerprint:
                    raise BridgeError(f"frame layout {layout.helper_layout_fingerprint()} != the plant's {hello.layout_fingerprint}")
                # refuse a controller whose behaviour the edge frame cannot carry.
                _validation_bridgeable_controller(controller)
                latency = int(getattr(controller, "latency_ticks", 0) or 0)
                framed_spec = assembly_framed_spec(spec, layout.helper_framed_sensors)
                # without '.applied' readbacks a compiled controller starts its held command from the channel init.
                if compiled and validation_hidden_warm_start_registers(framed_spec):
                    warnings.warn(f"bridge serve: {validation_hidden_warm_start_registers(framed_spec)} have no exposed "
                                  f"'.applied' readback: the external CompiledController starts its held command from "
                                  f"the channel init, not from the plant's warm-start registers as in-process",
                                  stacklevel=2)
                # restart the controller and validator on the framed interface and forget earlier unframed writes.
                controller.reset(framed_spec)
                validator = ActionValidator(framed_spec)
                unframed = {}
                # READY carries the layout fingerprint, the latency and a name of at most 32 bytes.
                name_bytes = str(getattr(controller, "name", type(controller).__name__)).encode()[:32]
                io_write_frame(transport, KIND["READY"], _READY.pack(layout.helper_layout_fingerprint().encode(), latency, 0,
                                                                  name_bytes))
                stats["resets"] += 1
                # the next frame uses the new layout.
                continue
            # after a handshake only OBS frames may arrive, and the message notes a missing HELLO.
            if kind != KIND["OBS"] or layout is None:
                raise BridgeError(f"unexpected {_KIND_NAME[kind]} frame" + ("" if layout else " before HELLO"))
            tick, sensors, new = layout.packing_decode_obs(payload)
            t0 = time.perf_counter()
            # derive the round-robin active ring from the observation tick.
            actions = validator.validation_actions(controller.step(Observation(tick, framed_spec.tick_s, sensors, new,
                                                                  framed_spec.helper_active_mask_at_tick(tick))))
            # clip a compiled controller's held command as in the runner.
            if compiled:
                helper_clip_held_command(controller, framed_spec)
            # accumulate the controller step time in seconds.
            stats["step_s"] += time.perf_counter() - t0
            # an unframed action must match the plant register because no update can reach it.
            for name, v in actions.items():
                # a framed action reaches the plant through ACT.
                if name in layout.helper_framed_actuators:
                    continue
                # the first unframed write must equal the known plant register.
                if name not in unframed:
                    integer_values = np.asarray(v, dtype=np.int64)
                    # look up the '.applied' readback of this actuator, which is absent when unframed.
                    readback = sensors.get(name + ".applied")
                    # a framed readback gives the plant's latched register.
                    if readback is not None:
                        plant_value = np.asarray(readback, dtype=np.int64).reshape(integer_values.shape)
                        what = "its framed latched register"
                    elif name in warm_registers:  # without a readback this side cannot know a warm-start register.
                        raise BridgeError(f"the controller wrote {name}, which is not in the frame (profile "
                                          f"{layout.profile!r}), and the plant's warm-start register of it is "
                                          f"unknown on this side; add {name} to actuators=")
                    else:  # the other controller-bound actuators start at their channel init.
                        plant_value = np.full(integer_values.shape, int(spec.channels[name].init), np.int64)
                        what = "its init value"
                    # the plant would never see a write that differs from its register.
                    if not np.array_equal(integer_values, plant_value):
                        raise BridgeError(f"the controller wrote {name} != {what} (the plant's register), but "
                                          f"{name} is not in the frame (profile {layout.profile!r}): the plant would "
                                          f"never see it; use profile='full' or add it to actuators=")
                    unframed[name] = np.array(v, copy=True)
                elif not np.array_equal(unframed[name], v):  # an unframed action must stay at its first value.
                    raise BridgeError(f"the controller changed {name}, which is not in the frame (profile "
                                      f"{layout.profile!r}); use profile='full' or add it to actuators=")
            io_write_frame(transport, KIND["ACT"], layout.packing_encode_act(tick, actions))
            stats["steps"] += 1
            # a step limit ends the exchange after this ACT.
            if max_steps is not None and stats["steps"] >= max_steps:
                break
    except BridgeError as e:  # report the protocol error to the plant.
        _io_send_error_frame(transport, str(e))
        # the local caller still receives the original error.
        raise
    except Exception as e:                                  # report a controller crash to the plant, then re-raise
        _io_send_error_frame(transport, f"{type(e).__name__}: {e}")
        # the local caller still receives the original error.
        raise
    # saturation counts exist only after a HELLO created the validator.
    if validator is not None:
        stats["saturation_counts"] = {k: v.tolist() for k, v in validator.helper_saturation_counts().items()}
    return stats
