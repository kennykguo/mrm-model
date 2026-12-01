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
    def packing_hello_payload(self: Hello) -> bytes:
        layout_json = json.dumps(self.layout, sort_keys=True).encode()
        return _HELLO_FIXED.pack(self.layout_fingerprint.encode(), self.spec_fingerprint.encode(),
                           self.profile.encode()[:16], self.n_batch, self.n_rings, self.n_lines, self.n_temp,
                           self.samples_per_step, self.period_ticks, self.obs_record_bytes, self.act_record_bytes,
                           self.obs_payload_bytes, self.act_payload_bytes, self.latency_ticks, self.tick_s,
                           len(layout_json)) + layout_json

    # a Hello from a HELLO payload.
    @classmethod
    def packing_unpack_hello(
        cls: type[Hello],
        payload: bytes,
    ) -> "Hello":
        if len(payload) < _HELLO_FIXED.size:
            raise BridgeError("HELLO frame too short")
        fields = _HELLO_FIXED.unpack_from(payload, 0)
        layout_json = payload[_HELLO_FIXED.size:_HELLO_FIXED.size + fields[-1]]      # v[-1] - length of the layout JSON
        if len(layout_json) != fields[-1]:
            raise BridgeError("HELLO frame truncated")

        def helper_padded_ascii_text(b):
            return b.rstrip(b"\0").decode()
        return cls(helper_padded_ascii_text(fields[0]), helper_padded_ascii_text(fields[1]), helper_padded_ascii_text(fields[2]), *fields[3:13], fields[13], fields[14],
            json.loads(layout_json))


# the HELLO that the plant sends for `spec` and `layout`.
def _assembly_hello(
    spec: ControllerSpec,
    layout: FrameLayout,
    latency_ticks: int,
) -> Hello:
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

    def __init__(
        self: BridgeController,
        transport: Transport,
        *,
        latency_ticks: int = 0,
        profile: str = "full",
        sensors: Sequence[str] | None = None,
        actuators: Sequence[str] | None = None,
        name: str = "bridge",
        keep_times: bool = False,
    ) -> None:
        self.transport = transport
        self.latency_ticks = int(latency_ticks)
        self.profile = profile
        self._sensors = None if sensors is None else list(sensors)
        self._actuators = None if actuators is None else list(actuators)
        self.name = name
        self.layout: FrameLayout | None = None
        self.spec: ControllerSpec | None = None
        self.remote_name: str | None = None
        self.stats = {"steps": 0, "resets": 0, "rt_s": 0.0, "rt_max_s": 0.0, "encode_s": 0.0, "decode_s": 0.0}
        self.rt_samples: list[float] | None = [] if keep_times else None
        self._closed = False

    # build the frame layout for `spec`, send HELLO and check the external side's READY.
    def reset(
        self: BridgeController,
        spec: ControllerSpec,
    ) -> None:
        if self._closed:
            raise BridgeError("bridge already closed")
        layout = FrameLayout.assembly_from_spec(spec, self.profile, sensors=self._sensors, actuators=self._actuators)
        hello = _assembly_hello(spec, layout, self.latency_ticks)
        io_write_frame(self.transport, KIND["HELLO"], hello.packing_hello_payload())
        payload = _io_read_expected_frame(self.transport, "READY")
        if len(payload) < _READY.size:
            raise BridgeError("READY frame too short")
        remote_fingerprint, remote_latency, _flags, remote_name = _READY.unpack_from(payload, 0)
        remote_fingerprint = remote_fingerprint.rstrip(b"\0").decode()
        if remote_fingerprint != layout.helper_layout_fingerprint():
            raise BridgeError(f"external controller built frame layout {remote_fingerprint}, the plant {layout.helper_layout_fingerprint()}")
        if int(remote_latency) != self.latency_ticks:
            raise BridgeError(f"external controller latency_ticks = {remote_latency}, BridgeController was built with "
                              f"{self.latency_ticks} (the plant's controller pipeline is sized from it)")
        self.remote_name = remote_name.rstrip(b"\0").decode()
        self.layout, self.spec = layout, spec
        self.stats["resets"] += 1

    # send the OBS frame of this edge and return the actions of the external controller's ACT frame.
    def step(
        self: BridgeController,
        obs: Observation,
    ) -> dict[str, np.ndarray]:
        layout = self.layout
        if layout is None:
            raise RuntimeError("BridgeController: call reset(spec) first")
        t0 = time.perf_counter()
        payload = layout.packing_encode_obs(obs.tick, obs.sensors, obs.new)
        header = _HEADER.pack(MAGIC, PROTOCOL_VERSION, KIND["OBS"], len(payload))
        t1 = time.perf_counter()
        self.transport.send(header + payload)
        act_payload = _io_read_expected_frame(self.transport, "ACT")
        t2 = time.perf_counter()
        tick, _mask, actions = layout.packing_decode_act(act_payload)
        if tick != obs.tick:
            raise BridgeError(f"lockstep lost: ACT for tick {tick}, OBS was tick {obs.tick}")
        t3 = time.perf_counter()
        stats = self.stats
        stats["steps"] += 1
        stats["encode_s"] += t1 - t0
        stats["rt_s"] += t2 - t1
        stats["rt_max_s"] = max(stats["rt_max_s"], t2 - t1)
        stats["decode_s"] += t3 - t2
        if self.rt_samples is not None:
            self.rt_samples.append(t2 - t1)
        return actions

    # mean wall time of one round trip (OBS write to ACT read), us.
    @property
    def helper_mean_round_trip_us(self: BridgeController) -> float:
        return 1e6 * self.stats["rt_s"] / max(1, self.stats["steps"])

    # send BYE and close the transport (waits for a spawned process).
    def close(self: BridgeController) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            io_write_frame(self.transport, KIND["BYE"])
        except (BridgeError, OSError):
            pass
        self.transport.close()

    def __enter__(self: BridgeController):
        return self

    def __exit__(
        self: BridgeController,
        *exc,
    ) -> None:
        self.close()


# controller side
# refuse a controller whose behaviour the edge frame cannot carry (raises BridgeError).
def _validation_bridgeable_controller(controller: Any) -> None:
    from mrm.control.api import helper_controller_fast_kernel
    if getattr(controller, "truth_fed", False):
        raise BridgeError(f"{getattr(controller, 'name', controller)!r} is Truth-fed (the oracle): Truth never "
                          f"crosses the bridge")
    if helper_controller_fast_kernel(controller) is not None:
        raise BridgeError(f"{getattr(controller, 'name', controller)!r} has a fast_kernel: its per-sample inputs and "
                          f"offsets are not in the edge frame, so a bridged run would silently drop it; "
                          f"run it in-process")


# actuators whose plant register starts at a warm-start code instead of the channel init (mrm.plant.plant reset — the heater and bias DAC registers).
# the other controller-bound actuators start at `ChannelSpec.init`.
def _helper_warm_start_registers() -> frozenset:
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
    controller: Any,
    spec: ControllerSpec,
    transport: Transport,
    *,
    max_steps: int | None = None,
) -> dict:
    from mrm.control.api import CompiledController
    from mrm.sim.vectors import clip_held_command, hidden_warm_start_registers
    stats = {"steps": 0, "resets": 0, "step_s": 0.0, "saturation_counts": {}}
    layout: FrameLayout | None = None
    framed_spec = spec                      # spec with only the framed sensors exposed (set at each HELLO)
    validator: ActionValidator | None = None
    unframed: dict[str, np.ndarray] = {}    # actions written outside the frame - their value at the first write
    warm_registers = _helper_warm_start_registers()
    compiled = isinstance(controller, CompiledController)
    try:
        while True:
            frame = io_read_frame(transport, eof_ok=True)
            if frame is None:                               # the plant closed the stream at a frame boundary
                break
            kind, payload = frame
            if kind == KIND["BYE"]:
                break
            if kind == KIND["HELLO"]:
                hello = Hello.packing_unpack_hello(payload)
                if hello.spec_fingerprint != spec.helper_spec_fingerprint():
                    raise BridgeError(f"plant ControllerSpec {hello.spec_fingerprint} != this side's "
                                      f"{spec.helper_spec_fingerprint()}: build both from the same config, scenario and batch")
                layout = FrameLayout.assembly_from_spec(spec, sensors=hello.layout["sensors"],
                                               actuators=hello.layout["actuators"]) \
                    if hello.profile == "custom" else FrameLayout.assembly_from_spec(spec, hello.profile)
                if layout.helper_layout_fingerprint() != hello.layout_fingerprint:
                    raise BridgeError(f"frame layout {layout.helper_layout_fingerprint()} != the plant's {hello.layout_fingerprint}")
                _validation_bridgeable_controller(controller)
                latency = int(getattr(controller, "latency_ticks", 0) or 0)
                framed_spec = assembly_framed_spec(spec, layout.helper_framed_sensors)
                if compiled and hidden_warm_start_registers(framed_spec):
                    warnings.warn(f"bridge serve: {hidden_warm_start_registers(framed_spec)} have no exposed "
                                  f"'.applied' readback: the external CompiledController starts its held command from "
                                  f"the channel init, not from the plant's warm-start registers as in-process",
                                  stacklevel=2)
                controller.reset(framed_spec)
                validator = ActionValidator(framed_spec)
                unframed = {}
                name_bytes = str(getattr(controller, "name", type(controller).__name__)).encode()[:32]
                io_write_frame(transport, KIND["READY"], _READY.pack(layout.helper_layout_fingerprint().encode(), latency, 0,
                                                                  name_bytes))
                stats["resets"] += 1
                continue
            if kind != KIND["OBS"] or layout is None:
                raise BridgeError(f"unexpected {_KIND_NAME[kind]} frame" + ("" if layout else " before HELLO"))
            tick, sensors, new = layout.packing_decode_obs(payload)
            t0 = time.perf_counter()
            # derive the round-robin active ring from the observation tick.
            actions = validator.validation_actions(controller.step(Observation(tick, framed_spec.tick_s, sensors, new,
                                                                  framed_spec.helper_active_mask_at_tick(tick))))
            if compiled:
                clip_held_command(controller, framed_spec)
            stats["step_s"] += time.perf_counter() - t0
            # an unframed action must match the plant register because no update can reach it.
            for name, v in actions.items():
                if name in layout.helper_framed_actuators:
                    continue
                if name not in unframed:
                    integer_values = np.asarray(v, dtype=np.int64)
                    readback = sensors.get(name + ".applied")
                    if readback is not None:
                        plant_value = np.asarray(readback, dtype=np.int64).reshape(integer_values.shape)
                        what = "its framed latched register"
                    elif name in warm_registers:
                        raise BridgeError(f"the controller wrote {name}, which is not in the frame (profile "
                                          f"{layout.profile!r}), and the plant's warm-start register of it is "
                                          f"unknown on this side; add {name} to actuators=")
                    else:
                        plant_value = np.full(integer_values.shape, int(spec.channels[name].init), np.int64)
                        what = "its init value"
                    if not np.array_equal(integer_values, plant_value):
                        raise BridgeError(f"the controller wrote {name} != {what} (the plant's register), but "
                                          f"{name} is not in the frame (profile {layout.profile!r}): the plant would "
                                          f"never see it; use profile='full' or add it to actuators=")
                    unframed[name] = np.array(v, copy=True)
                elif not np.array_equal(unframed[name], v):
                    raise BridgeError(f"the controller changed {name}, which is not in the frame (profile "
                                      f"{layout.profile!r}); use profile='full' or add it to actuators=")
            io_write_frame(transport, KIND["ACT"], layout.packing_encode_act(tick, actions))
            stats["steps"] += 1
            if max_steps is not None and stats["steps"] >= max_steps:
                break
    except BridgeError as e:
        _io_send_error_frame(transport, str(e))
        raise
    except Exception as e:                                  # report a controller crash to the plant, then re-raise
        _io_send_error_frame(transport, f"{type(e).__name__}: {e}")
        raise
    if validator is not None:
        stats["saturation_counts"] = {k: v.tolist() for k, v in validator.helper_saturation_counts().items()}
    return stats
