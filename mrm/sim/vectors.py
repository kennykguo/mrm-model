# record and replay exact controller observations and actions.
# `io_run_recorded` wraps a controller with `VectorRecorder` and runs the plant through the Python controller path.
# each edge records the flat integer ABI seen by the controller.
# `io_save_vectors` saves versioned NPZ and optional hex files.
# `io_load_vectors` verifies the format, ABI version, and array hash.
# replay needs no plant.
# `validation_replay_controller` uses the Python controller interface and a matching ControllerSpec.
# `validation_replay_compiled_abi` calls compiled init/step functions using saved spec arrays and entry commands.
# compare actions bit for bit to check a Python, compiled, C, or RTL implementation against the recording.
# retain the distinction between raw output and held command.
# act records the controller output before plant validation.
# act_in records the already clipped held command entering a compiled step.
# written marks channels returned by the controller.
# reset_before marks the first edge after each controller reset.
# hex files store one 64-bit two's-complement word per line in record, world, element order for Verilog readmemh.
# layout.vh supplies sizes and channel offsets in words.
# NPZ also stores fingerprints, layout rows, seeds, and run metadata.
# array names and their hash order are part of the saved-file contract.
# edge vectors cannot capture per-sample fast kernels or truth-fed controllers.
# recording memory grows with edges times worlds times vector size.
# max_steps caps recorded edges while the underlying run continues.
# the stream container lives in mrm.sim.vector_stream and the hex and Verilog writers in mrm.sim.vector_hex.
# this module re-exports both, so callers keep using mrm.sim.vectors.

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from mrm.control.api import CompiledController, Controller, ControllerSpec, Observation
from mrm.core.channels import ABI_VERSION
from mrm.sim.vector_hex import assembly_verilog_layout_header, io_read_hex_words, io_write_hex_words
from mrm.sim.vector_stream import FORMAT, VectorError, VectorStream

__all__ = ["FORMAT", "VectorStream", "VectorRecorder", "RecordedRun", "ReplayResult", "VectorError", "io_run_recorded",
           "io_save_vectors", "io_load_vectors", "validation_replay_controller", "validation_replay_compiled_abi",
           "validation_compare_actions", "io_write_hex_words", "io_read_hex_words", "assembly_verilog_layout_header",
           "packing_observation_from_flat", "helper_vector_stream_of", "helper_clip_held_command",
           "validation_hidden_warm_start_registers"]


# the VectorStream of a VectorStream, a VectorRecorder, a RecordedRun or any object with `.vectors`.
def helper_vector_stream_of(
    run: Any,  # run = source (1) - VectorStream, VectorRecorder, RecordedRun or object with .vectors - type Any
) -> (
    VectorStream  # stream = stream (1) - the recorded controller-edge arrays - type VectorStream
):
    # a stream is returned as given.
    if isinstance(run, VectorStream):
        return run
    # a recorder builds its stream from the edges recorded so far.
    if isinstance(run, VectorRecorder):
        return run.packing_vector_stream()
    vectors = getattr(run, "vectors", None)
    # otherwise use a recorded .vectors attribute.
    if isinstance(vectors, VectorStream):
        return vectors
    raise TypeError(f"no recorded vectors in {type(run).__name__}: record the run with mrm.sim.vectors."
                    f"io_run_recorded(...) or wrap the controller in VectorRecorder")


# recording
# clip the compiled controller's held command in place to channel ranges.
# the next step must see the same held codes as an in-process run.
# external recording, replay, and bridge endpoints must mirror the engine clip.
# leave the returned action dictionary unchanged so validation still sees and counts the raw out-of-range request.
def helper_clip_held_command(
    ctrl: CompiledController,  # ctrl = controller (1) - compiled controller whose held command act is clipped in place - type CompiledController
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
) -> (
    None  # return = None - ctrl.act is clipped in place to channel ranges - type None
):
    # clip each action channel's words to its declared code range.
    for field_info in spec.layout.act:
        channel = spec.channels[field_info.name]
        # clip in place within the channel's offset to offset + size words.
        np.clip(ctrl.act[:, field_info.offset:field_info.offset + field_info.size], channel.min, channel.max,
            out=ctrl.act[:, field_info.offset:field_info.offset + field_info.size])


# list controller-owned heater/bias channels lacking applied-code readback.
# the runner knows warm-start registers directly.
# an external controller can recover them only through readback, otherwise it starts from channel init.
# report this case because policies that use the initial held code can diverge.
def validation_hidden_warm_start_registers(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
) -> (
    list[str]  # names = channels (1) - controller-owned heater or bias channels without an .applied readback - type list of str
):
    actuators = {f.name for f in spec.layout.act}
    # a channel is hidden when its applied-code readback is not exposed.
    return [n for n in ("tx.heater", "tx.bias") if n in actuators and n + ".applied" not in spec.channels]


# controller wrapper that records edge I/O while forwarding controller behavior.
# the wrapper selects the runner's Python path.
# compiled controllers still run the same compiled step per world.
# recover entry commands from applied-register readbacks and clip held commands after each step to mirror engine behavior.
# record raw returned actions separately.
# forward telemetry, calibration methods, and parameters to the wrapped controller.
class VectorRecorder:

    # wrap a controller with an empty recording.
    def __init__(
        self: VectorRecorder,  # self = recorder (1) - controller wrapper that records edge I/O - type VectorRecorder
        controller: Any,  # controller = controller (1) - wrapped controller whose edge I/O is recorded - type Any
        *,
        max_steps: int | None = None,  # max_steps = K_max (edges) - recorded-edge cap, or None for no cap - type int or None
    ) -> (
        None  # return = None - initializes the wrapper and its empty recording - type None
    ):
        # truth-fed controllers read Truth, which edge vectors cannot capture.
        if getattr(controller, "truth_fed", False):
            raise TypeError("a Truth-fed controller (the oracle) cannot be recorded: it reads Truth, not the "
                            "observation")
        # per-sample fast-kernel inputs are not in the edge observation.
        if getattr(controller, "fast_kernel", None) is not None:
            raise TypeError(f"{getattr(controller, 'name', controller)!r} has a fast_kernel: its per-sample inputs "
                            f"are not in the edge observation, so its vectors would not replay")
        self.inner = controller
        self.name = str(getattr(controller, "name", type(controller).__name__))
        self.latency_ticks = int(getattr(controller, "latency_ticks", 0) or 0)
        # keep no cap when max_steps is None.
        self.max_steps = None if max_steps is None else int(max_steps)
        self.spec: ControllerSpec | None = None
        self._helper_clear_recording()

    # forward telemetry, load_factory_cal, params and other missing attributes to the wrapped controller.
    def __getattr__(
        self: VectorRecorder,  # self = recorder (1) - controller wrapper that records edge I/O - type VectorRecorder
        item: str,  # item = name (1) - attribute name not found on the wrapper - type str
    ) -> (
        Any  # value = attribute (1) - the wrapped controller's attribute - type Any
    ):
        # a missing inner attribute raises instead of recursing through __getattr__.
        if item == "inner":
            raise AttributeError(item)
        return getattr(self.inner, item)

    # drop everything recorded so far.
    def _helper_clear_recording(
        self: VectorRecorder,  # self = recorder (1) - controller wrapper that records edge I/O - type VectorRecorder
    ) -> (
        None  # return = None - empties the recording lists and flags - type None
    ):
        self._ticks: list[int] = []
        self._obs: list[np.ndarray] = []
        self._act: list[np.ndarray] = []
        self._act_in: list[np.ndarray] = []
        self._written: list[np.ndarray] = []
        self._reset: list[bool] = []
        # the first edge recorded after clearing is marked reset_before.
        self._pending_reset = True
        self.truncated = False
        self._spec_arrays = None

    # reset the wrapped controller.
    # the next recorded edge gets `reset_before`.
    def reset(
        self: VectorRecorder,  # self = recorder (1) - controller wrapper that records edge I/O - type VectorRecorder
        spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    ) -> (
        None  # return = None - resets the wrapped controller and marks the next recorded edge - type None
    ):
        # a new or changed layout is accepted only before any edge is recorded.
        if self.spec is None or spec.layout.helper_layout_fingerprint() != self.spec.layout.helper_layout_fingerprint():
            # a layout change mid-recording would mix two ABIs.
            if self.spec is not None and self._ticks:
                raise VectorError("the controller was reset with a different ABI layout mid-run")
        self.spec = spec
        self.inner.reset(spec)
        self._pending_reset = True
        # compiled controllers carry spec arrays that support compiled replay.
        if isinstance(self.inner, CompiledController):
            hidden = validation_hidden_warm_start_registers(spec)
            # the recorded held command starts from channel init when warm-start registers are hidden.
            if hidden:
                warnings.warn(f"VectorRecorder: {hidden} are bound to the controller but their '.applied' readbacks "
                              f"are not exposed: the recorded CompiledController starts its held command from the "
                              f"channel init, not from the plant's warm-start registers, so the recorded run can "
                              f"differ from the in-process one", stacklevel=2)
            integer_spec = np.array(self.inner.spec_i64, dtype=np.int64, copy=True)
            float_spec = np.array(self.inner.spec_f64, dtype=np.float64, copy=True)
            # the spec arrays must stay the same across controller resets.
            if self._spec_arrays is not None and not (np.array_equal(integer_spec, self._spec_arrays[0])
                                                      and np.array_equal(float_spec, self._spec_arrays[1])):
                raise VectorError("spec arrays changed at a controller reset")
            self._spec_arrays = (integer_spec, float_spec)

    # the CompiledController's held command on entry of step (its own .applied rule on the first step).
    # axes - B = worlds.
    def _helper_entry_held_command(
        self: VectorRecorder,  # self = recorder (1) - controller wrapper that records edge I/O - type VectorRecorder
        obs: Observation,  # obs = observation (mixed units) - released sensor values and new-sample flags at this edge - type Observation
    ) -> (
        np.ndarray  # held = commands (codes) - held command entering step, shape (B, act_size) - type int64 ndarray
    ):
        controller = self.inner
        held = np.array(controller.act, dtype=np.int64, copy=True)
        # before the first synced step, recover entry commands from applied-register readbacks.
        if not controller._act_synced:
            # copy each action channel's exposed readback into its words.
            for field_info in self.spec.layout.act:
                # the readback channel is the action name with .applied appended.
                readback = field_info.name + ".applied"
                # channels without a readback keep the controller's own held value.
                if readback in obs.sensors:
                    # write the readback into the channel's offset to offset + size words.
                    held[:, field_info.offset:field_info.offset + field_info.size] = np.asarray(obs.sensors[readback]).reshape(held.shape[0], -1)
        return held

    # step the controller and optionally append this edge's I/O to the recording.
    # capture obs, raw actions, written-channel flags, entry held commands, and reset markers.
    # max_steps stops recording, not control.
    # mirror the compiled held-code clip before returning the original action dictionary.
    def step(
        self: VectorRecorder,  # self = recorder (1) - controller wrapper that records edge I/O - type VectorRecorder
        obs: Observation,  # obs = observation (mixed units) - released sensor values and new-sample flags at this edge - type Observation
    ) -> (
        dict[str, np.ndarray]  # actions = commands (codes) - the wrapped controller's raw action dictionary, returned unchanged - type dict of str to ndarray, each with its channel shape
    ):
        spec = self.spec
        # recording needs the layout from reset.
        if spec is None:
            raise RuntimeError("VectorRecorder: call reset(spec) first")
        layout = spec.layout
        B = spec.n_batch
        record = self.max_steps is None or len(self._ticks) < self.max_steps
        # pack the observation only for recorded edges.
        observation_vector = layout.packing_observations(obs.tick, obs.sensors, obs.new, obs.helper_active_ring) if record else None
        compiled = isinstance(self.inner, CompiledController)
        # compiled controllers also record their entry held command.
        act_in = self._helper_entry_held_command(obs) if compiled else None
        actions = self.inner.step(obs)
        if compiled:
            # mirror the runner clip so the next step sees the applied held command.
            helper_clip_held_command(self.inner, spec)
        # append this edge's vectors while under the max_steps cap.
        if record:
            # Python controllers start from zeros, compiled ones from the entry held command.
            action_vector = np.zeros((B, layout.act_size), dtype=np.int64) if act_in is None else act_in.copy()
            written_flags = np.zeros(len(layout.act), dtype=bool)
            # pack each returned action channel and mark it written.
            for j, field_info in enumerate(layout.act):
                # channels missing from the dictionary stay unwritten.
                if field_info.name in actions:
                    value = np.asarray(actions[field_info.name])
                    # clamp uint64 values at the int64 maximum so the cast cannot wrap.
                    if value.dtype == np.uint64:
                        # 2**63 - 1 is the largest int64 value.
                        value = np.minimum(value, np.uint64(2**63 - 1))
                    # write the value into the channel's offset to offset + size words.
                    action_vector[:, field_info.offset:field_info.offset + field_info.size] = value.astype(np.int64).reshape(B, field_info.size)
                    written_flags[j] = True
            # append the edge's tick, vectors, written flags and reset marker.
            self._ticks.append(int(obs.tick))
            self._obs.append(observation_vector)
            self._act.append(action_vector)
            # only compiled controllers have an entry held command.
            if act_in is not None:
                self._act_in.append(act_in)
            self._written.append(written_flags)
            self._reset.append(self._pending_reset)
            self._pending_reset = False
        else:
            # past max_steps, mark the recording truncated while control continues.
            self.truncated = True
        return actions

    # return copied edge arrays with layout, spec fingerprints, and run metadata.
    def packing_vector_stream(
        self: VectorRecorder,  # self = recorder (1) - controller wrapper that records edge I/O - type VectorRecorder
        meta: Mapping[str, Any] | None = None,  # meta = metadata (1) - extra run metadata merged into the stream - type mapping or None
    ) -> (
        VectorStream  # stream = stream (1) - copied edge arrays with layout, fingerprints and metadata - type VectorStream
    ):
        spec = self.spec
        # without a reset there is no layout to describe.
        if spec is None:
            raise RuntimeError("nothing recorded: the controller was never reset")
        K, B = len(self._ticks), spec.n_batch
        layout = spec.layout
        # with no recorded edges, return an empty observation array.
        obs = np.stack(self._obs) if K else np.zeros((0, B, layout.obs_size), np.int64)
        # with no recorded edges, return an empty action array.
        act = np.stack(self._act) if K else np.zeros((0, B, layout.act_size), np.int64)
        # only compiled controllers record entry held commands.
        act_in = (np.stack(self._act_in) if self._act_in else None) if isinstance(self.inner, CompiledController) \
            else None
        # a compiled recording with no edges still gets an empty act_in.
        if isinstance(self.inner, CompiledController) and act_in is None:
            act_in = np.zeros((0, B, layout.act_size), np.int64)
        metadata = {"controller": self.name, "controller_class": f"{type(self.inner).__module__}."
                                                          f"{type(self.inner).__qualname__}",
             "latency_ticks": self.latency_ticks, "truncated": bool(self.truncated), "n_batch": B,
             "n_rings": spec.n_rings, "tick_s": spec.tick_s, "period_ticks": spec.period_ticks,
             "samples_per_step": spec.samples_per_step}
        # FxpPi reports its registers with packing_register_settings; other controllers may keep a describe hook.
        describe = getattr(self.inner, "packing_register_settings", None)
        # fall back to a describe hook.
        if not callable(describe):
            describe = getattr(self.inner, "describe", None)
        # store the controller's reported parameters when it has a hook.
        if callable(describe):
            metadata["controller_params"] = describe()
        metadata.update(dict(meta or {}))
        # spec arrays exist only for compiled recordings.
        integer_spec, float_spec = (self._spec_arrays if self._spec_arrays is not None else (None, None))
        # with no recorded edges, the written flags are an empty array.
        return VectorStream(
            ticks=np.asarray(self._ticks, dtype=np.int64), obs=obs, act=act,
            written=(np.stack(self._written) if K else np.zeros((0, len(layout.act)), bool)),
            reset_before=np.asarray(self._reset, dtype=bool), layout_rows=_packing_json_layout_rows(layout.packing_layout_rows()),
            layout_fingerprint=layout.helper_layout_fingerprint(), spec_fingerprint=spec.helper_spec_fingerprint(), act_in=act_in,
            spec_i64=integer_spec, spec_f64=float_spec, meta=metadata)


# layout rows with their shape as a list (JSON form).
def _packing_json_layout_rows(
    rows: list[dict],  # rows = rows (1) - layout rows of the controller interface - type list of dict
) -> (
    list[dict]  # rows = rows (1) - copies with shape stored as a list - type list of dict
):
    return [dict(r, shape=list(r["shape"])) for r in rows]


# a RunResult and the vectors recorded during it.
# Attribute access falls through to the RunResult.
@dataclass
class RecordedRun:
    result: Any
    vectors: VectorStream

    # read other attributes from the RunResult.
    def __getattr__(
        self: RecordedRun,  # self = run (mixed units) - a RunResult and its recorded vectors - type RecordedRun
        item: str,  # item = name (1) - attribute name not found on the record - type str
    ) -> (
        Any  # value = attribute (1) - the RunResult's attribute - type Any
    ):
        # a missing result or vectors field raises instead of recursing through __getattr__.
        if item in ("result", "vectors"):
            raise AttributeError(item)
        return getattr(self.result, item)


# run through the recorder wrapper and return results plus controller vectors.
# accept a controller object or registry name with controller_params.
# recording uses the Python path.
# retain config and scenario fingerprints, stream seeds, duration, ticks, and reset options in the vector metadata.
def io_run_recorded(
    cfg_or_params: Any,  # cfg_or_params = device (1) - preset, configuration or realized bank passed to runner.physics_run_scenario - type Any
    controller: Controller | str,  # controller = controller (1) - controller object or registry name - type Controller or str
    scenario: Any = None,  # scenario = disturbance (1) - schedule, registered name or None to use the config, passed to runner.physics_run_scenario - type Any
    duration_s: float = 1e-3,  # duration_s = t (s) - simulated run length - type float scalar
    *,
    max_steps: int | None = None,  # max_steps = K_max (edges) - recorded-edge cap, or None for no cap - type int or None
    **run_kwargs: Any,  # run_kwargs = options (mixed units) - further keyword settings of runner.physics_run_scenario - type Any
) -> (
    RecordedRun  # recorded = run (mixed units) - the RunResult and its controller vectors - type RecordedRun
):
    from mrm.sim import runner
    # a registry name is built with controller_params from the run options.
    if isinstance(controller, str):
        from mrm.control import registry
        controller = registry.assembly_controller(controller, dict(run_kwargs.pop("controller_params", None) or {}))
    recorder = VectorRecorder(controller, max_steps=max_steps)
    # recording uses the Python path, where each edge passes through the wrapper.
    if run_kwargs.get("path", "auto") == "compiled":
        raise ValueError("vectors are recorded on the Python path (path='python' or 'auto')")
    result = runner.physics_run_scenario(cfg_or_params, recorder, scenario, duration_s, **run_kwargs)
    manifest_inputs = result.manifest_inputs
    meta = {k: manifest_inputs.get(k) for k in ("config_fingerprint", "config_hash", "seeds", "scenario",
        "scenario_fingerprint",
                                   "duration_s", "n_ticks", "dt_s", "spec_fingerprint")}
    meta["warm_start"] = {k: manifest_inputs.get("warm_start", {}).get(k) for k in ("reset_protocol", "factory_table")}
    return RecordedRun(result=result, vectors=recorder.packing_vector_stream(meta=_helper_json_round_trip(meta)))


# `x` passed through JSON (numpy values become plain numbers and lists).
def _helper_json_round_trip(
    x: Any,  # x = value (1) - metadata value to make JSON-safe - type Any
) -> (
    Any  # value = value (1) - x after a JSON round trip - type Any
):
    return json.loads(json.dumps(x, default=_helper_json_fallback))


# jSON encoder fallback for numpy values, sets and tuples (anything else — its repr).
def _helper_json_fallback(
    o: Any,  # o = value (1) - object the JSON encoder cannot serialize - type Any
) -> (
    Any  # value = value (1) - a JSON-serializable replacement - type Any
):
    # numpy integers become Python ints.
    if isinstance(o, np.integer):
        return int(o)
    # numpy floats become Python floats.
    if isinstance(o, np.floating):
        return float(o)
    # arrays become nested lists.
    if isinstance(o, np.ndarray):
        return o.tolist()
    # sets and tuples become lists.
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    # anything else is stored as its repr.
    return repr(o)


# files
# `path` without a trailing '.npz' (the directory is kept).
# io_save_vectors appends each file's suffix to it.
def _helper_vector_file_stem(
    path: str | Path,  # path = path (1) - file path - type str or Path
) -> (
    Path  # stem = stem (1) - path without a trailing .npz - type Path
):
    path_obj = Path(path)
    # drop a trailing .npz so each artifact can append its own suffix.
    return path_obj.with_suffix("") if path_obj.suffix == ".npz" else path_obj


# save edge arrays, metadata, and a checksum to an NPZ file.
# path is a filename stem.
# create its parent directory.
# with hex enabled, also write observation, action, optional entry-action, tick, and written-mask files, plus a Verilog layout header.
# return the path of each written artifact.
def io_save_vectors(
    run: Any,  # run = source (1) - VectorStream, VectorRecorder, RecordedRun or object with .vectors - type Any
    path: str | Path,  # path = stem (1) - filename stem, with or without .npz - type str or Path
    *,
    hex: bool = True,  # hex = hex (1) - also write hex files and the Verilog layout header - type bool scalar
    meta: Mapping[str, Any] | None = None,  # meta = metadata (1) - extra metadata merged into the file header - type mapping or None
) -> (
    dict[str, Path]  # paths = paths (1) - written artifact path keyed by kind - type dict of str to Path
):
    vec = helper_vector_stream_of(run)
    stem = _helper_vector_file_stem(path)
    stem.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(vec.meta)
    metadata.update(dict(meta or {}))
    header = {"format": FORMAT, "abi_version": ABI_VERSION, "layout_fingerprint": vec.layout_fingerprint,
            "spec_fingerprint": vec.spec_fingerprint, "layout": vec.layout_rows, "n_records": vec.helper_record_count,
            "n_batch": vec.helper_world_count, "obs_size": vec.packing_obs_size, "act_size": vec.packing_act_size,
            "act_channels": [r["name"] for r in vec.packing_act_rows], "sha256": vec.io_array_checksum(), "meta": metadata}
    # store the header as a JSON string beside the arrays.
    arrays = vec.packing_hashed_arrays()
    arrays["meta_json"] = np.array(json.dumps(header, sort_keys=True, default=_helper_json_fallback))
    out: dict[str, Path] = {"npz": stem.with_suffix(".npz")}
    np.savez_compressed(out["npz"], **arrays)
    # hex files and a Verilog layout header are optional.
    if hex:
        note = [f"{FORMAT} layout {vec.layout_fingerprint} spec {vec.spec_fingerprint} sha256 {header['sha256'][:16]}"]
        K, B = vec.helper_record_count, vec.helper_world_count
        # each hex file is named stem plus its own suffix.
        out["obs_hex"] = io_write_hex_words(stem.with_name(stem.name + ".obs.hex"), vec.obs,
                                   note + [f"obs_i64: K={K} B={B} OBS_SIZE={vec.packing_obs_size}, order (k, b, i)"])
        out["act_hex"] = io_write_hex_words(stem.with_name(stem.name + ".act.hex"), vec.act,
                                   note + [f"act_i64 after step: K={K} B={B} ACT_SIZE={vec.packing_act_size}, order (k, b, i)"])
        # entry held commands exist only for compiled recordings.
        if vec.act_in is not None:
            # entry held commands use the action vector size.
            out["act_in_hex"] = io_write_hex_words(stem.with_name(stem.name + ".act_in.hex"), vec.act_in,
                                          note + [f"act_i64 held on entry: K={K} B={B} ACT_SIZE={vec.packing_act_size}"])
        # one tick word per recorded edge.
        out["ticks_hex"] = io_write_hex_words(stem.with_name(stem.name + ".ticks.hex"), vec.ticks, note + [f"ticks: K={K}"])
        bits = np.zeros(K, dtype=np.int64)
        # pack each edge's written flags into one word, bit j for action channel j.
        for j in range(vec.written.shape[1]):
            # set bit j where channel j was written at that edge.
            bits |= vec.written[:, j].astype(np.int64) << j
        # the header lists which bit belongs to each action channel.
        out["written_hex"] = io_write_hex_words(stem.with_name(stem.name + ".written.hex"), bits,
                                       note + ["bit j = action channel j written: "
                                               + ", ".join(f"{j}={r['name']}" for j, r in enumerate(vec.packing_act_rows))])
        # write the Verilog layout header beside the hex files.
        header_path = stem.with_name(stem.name + ".layout.vh")
        header_path.write_text(assembly_verilog_layout_header(vec))
        out["vh"] = header_path
    return out


# load a vector NPZ after checking format, ABI version, and its array checksum.
def io_load_vectors(
    path: str | Path,  # path = path (1) - vector file, with or without .npz - type str or Path
) -> (
    VectorStream  # stream = stream (1) - the verified recorded arrays and interface - type VectorStream
):
    vector_path = Path(path)
    # a stem without .npz gets the suffix appended.
    if vector_path.suffix != ".npz":
        # append .npz to the file name.
        vector_path = vector_path.with_name(vector_path.name + ".npz")
    # read the header and arrays, then close the archive.
    with np.load(vector_path, allow_pickle=False) as archive:
        # a file without meta_json is not a vector file.
        if "meta_json" not in archive.files:
            raise VectorError(f"{vector_path}: not a {FORMAT} file (no meta_json)")
        header = json.loads(str(archive["meta_json"]))
        arrays = {k: np.array(archive[k]) for k in archive.files if k != "meta_json"}
    # refuse any other file format tag.
    if header.get("format") != FORMAT:
        raise VectorError(f"{vector_path}: format {header.get('format')!r}, this reader understands {FORMAT!r}")
    # the ABI version must match this reader's.
    if int(header.get("abi_version", -1)) != ABI_VERSION:
        raise VectorError(f"{vector_path}: ABI version {header.get('abi_version')} != {ABI_VERSION}")
    vec = VectorStream(ticks=arrays["ticks"], obs=arrays["obs"], act=arrays["act"], written=arrays["written"],
                       reset_before=arrays["reset_before"], layout_rows=header["layout"],
                       layout_fingerprint=header["layout_fingerprint"], spec_fingerprint=header["spec_fingerprint"],
                       act_in=arrays.get("act_in"), spec_i64=arrays.get("spec_i64"), spec_f64=arrays.get("spec_f64"),
                       meta=header.get("meta", {}))
    # a different checksum means the arrays were corrupted or edited.
    if vec.io_array_checksum() != header.get("sha256"):
        raise VectorError(f"{vector_path}: sha256 of the arrays does not match the recorded one (file corrupted or edited)")
    return vec


# replay
# an Observation (B worlds) from flat obs_i64 rows (B, obs_size) in `spec.layout` (channel dtypes).
# `active` is an (N,) bool mask of the ring that a round-robin schedule serves at this edge (from the header), or None when the header's active ring is -1 (every ring is served).
# axes - B = worlds.
def packing_observation_from_flat(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    obs_i64: np.ndarray,  # obs_i64 = obs (codes) - flat observation rows, shape (B, obs_size) or (obs_size,) - type int64 ndarray
    tick: int | None = None,  # tick = k (ticks) - edge tick, or None to use the recorded header tick - type int or None
) -> (
    Observation  # observation = observation (mixed units) - sensor values, new-sample flags and active-ring mask - type Observation
):
    observation_vector = np.asarray(obs_i64, dtype=np.int64)
    # a single row is treated as one world.
    if observation_vector.ndim == 1:
        observation_vector = observation_vector[None, :]
    recorded_tick, active_ring, sensors, new = spec.layout.packing_sensor_views(observation_vector)
    active = None
    # a round-robin edge marks only its active ring as served.
    if active_ring >= 0:
        active = np.zeros(spec.n_rings, dtype=bool)
        active[active_ring] = True
    # an explicit tick overrides the recorded header tick.
    return Observation(int(recorded_tick if tick is None else tick), spec.tick_s, sensors, new, active)


# actions of a replay and their comparison with the recording.
@dataclass
class ReplayResult:
    act: np.ndarray                 # (K, B, act_size) int64
    written: np.ndarray             # (K, n_act_fields) bool
    mismatches: int                 # number of (k, b, element) differences on written channels
    first: dict | None              # the first mismatch {k, tick, b, channel, index, recorded, replayed}

    # true when the replay matched the recording on every written channel.
    @property
    def validation_replay_matched(
        self: ReplayResult,  # self = result (codes) - replayed actions and their comparison - type ReplayResult
    ) -> (
        bool  # ok = ok (1) - whether no written action element differed - type bool scalar
    ):
        return self.mismatches == 0


# raise VectorError unless `spec` has the layout (and, with `check_spec`, the spec fingerprint) and the B of the vectors.
def _validation_replay_layout(
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    vec: VectorStream,  # vec = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    check_spec: bool,  # check_spec = check (1) - also require the same spec fingerprint - type bool scalar
) -> (
    None  # return = None - returns when compatible and raises VectorError otherwise - type None
):
    # the layout fingerprints must match.
    if spec.layout.helper_layout_fingerprint() != vec.layout_fingerprint:
        raise VectorError(f"layout {spec.layout.helper_layout_fingerprint()} of this spec != {vec.layout_fingerprint} of the "
                          f"vectors")
    # with check_spec, the spec fingerprints must also match.
    if check_spec and spec.helper_spec_fingerprint() != vec.spec_fingerprint:
        raise VectorError(f"ControllerSpec {spec.helper_spec_fingerprint()} != {vec.spec_fingerprint} of the vectors (pass "
                          f"check_spec=False to replay against another spec with the same layout)")
    # the batch sizes must match.
    if spec.n_batch != vec.helper_world_count:
        raise VectorError(f"spec B = {spec.n_batch}, vectors B = {vec.helper_world_count}")


# feed saved observations through a controller and compare recorded action channels.
# require a matching layout and batch size.
# also check the spec fingerprint unless check_spec is false.
# reset on each reset_before marker.
# clip compiled held commands after each step as in the original run.
def validation_replay_controller(
    controller: Controller,  # controller = controller (1) - controller stepped through its Python interface - type Controller
    vec: VectorStream,  # vec = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    spec: ControllerSpec,  # spec = spec (mixed units) - controller channel layout, sensor names and allowed actuator ranges - type ControllerSpec
    *,
    check_spec: bool = True,  # check_spec = check (1) - also require the same spec fingerprint - type bool scalar
) -> (
    ReplayResult  # result = result (codes) - replayed actions and their comparison - type ReplayResult
):
    _validation_replay_layout(spec, vec, check_spec)
    layout = spec.layout
    K, B = vec.helper_record_count, vec.helper_world_count
    out = np.zeros((K, B, layout.act_size), dtype=np.int64)
    written_flags = np.zeros((K, len(layout.act)), dtype=bool)
    compiled = isinstance(controller, CompiledController)
    # feed each recorded edge in order.
    for k in range(K):
        # reset where the recording marked a controller reset.
        if vec.reset_before[k]:
            controller.reset(spec)
        obs = packing_observation_from_flat(spec, vec.obs[k], int(vec.ticks[k]))
        actions = controller.step(obs)
        if compiled:                      # the plant's clip of the held command, as in the recording
            helper_clip_held_command(controller, spec)
        # seed actions from recorded entry held commands when every edge has one.
        held = vec.act_in[k] if (vec.act_in is not None and vec.act_in.shape[0] == K) else None
        # without entry commands, unwritten channels stay zero.
        action_vector = np.zeros((B, layout.act_size), np.int64) if held is None else held.copy()
        # pack each returned action channel and mark it written.
        for j, field_info in enumerate(layout.act):
            # channels missing from the dictionary stay unwritten.
            if field_info.name in actions:
                # write the value into the channel's offset to offset + size words.
                action_vector[:, field_info.offset:field_info.offset + field_info.size] = (
                    np.asarray(actions[field_info.name]).astype(np.int64).reshape(B, field_info.size))
                written_flags[k, j] = True
        out[k] = action_vector
    return _validation_replay_result(vec, out, written_flags)


# replay compiled init and step functions using saved flat arrays.
# initialize independent state for each world and repeat initialization at reset markers.
# seed each step's action vector from recorded act_in.
# spec arrays default to the recording but may be supplied explicitly.
# return replayed actions and the comparison, without building a ControllerSpec or plant.
def validation_replay_compiled_abi(
    init_fn: Callable,  # init_fn = init (1) - compiled init function returning parameter and state arrays from the spec arrays - type Callable
    step_fn: Callable,  # step_fn = step (1) - compiled step function that updates the action vector in place - type Callable
    vec: VectorStream,  # vec = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    *,
    spec_i64: np.ndarray | None = None,  # spec_i64 = spec_i (1) - flat integer spec array of any length overriding the recording, or None - type int64 ndarray or None
    spec_f64: np.ndarray | None = None,  # spec_f64 = spec_f (1) - flat float spec array of any length overriding the recording, or None - type float64 ndarray or None
) -> (
    ReplayResult  # result = result (codes) - replayed actions and their comparison - type ReplayResult
):
    # supplied integer spec arrays override the recorded ones.
    integer_spec = vec.spec_i64 if spec_i64 is None else np.asarray(spec_i64, np.int64)
    # supplied float spec arrays override the recorded ones.
    float_spec = vec.spec_f64 if spec_f64 is None else np.asarray(spec_f64, np.float64)
    # Python controller recordings carry no spec arrays.
    if integer_spec is None or float_spec is None:
        raise VectorError("no spec arrays in these vectors (recorded from a Python controller): pass spec_i64 and "
                          "spec_f64")
    # each step starts from the recorded entry held command of its edge.
    if vec.act_in is None or vec.act_in.shape[0] != vec.helper_record_count:
        raise VectorError("validation_replay_compiled_abi needs the held commands act_in (a CompiledController recording)")
    K, B = vec.helper_record_count, vec.helper_world_count
    out = np.zeros_like(vec.act)
    state = None
    # replay each recorded edge in order.
    for k in range(K):
        # initialize independent state for each world at the start and at reset markers.
        if state is None or vec.reset_before[k]:
            state = []
            # each world gets its own parameter and state arrays.
            for _b in range(B):
                p, pf, s, sfs = init_fn(integer_spec, float_spec)
                state.append((np.array(p, np.int64), np.array(pf, np.float64), np.array(s, np.int64),
                              np.array(sfs, np.float64)))
        # step each world from its recorded entry command.
        for b in range(B):
            action_vector = np.array(vec.act_in[k, b], dtype=np.int64, copy=True)
            observation_vector = np.ascontiguousarray(vec.obs[k, b])
            p, pf, s, sfs = state[b]
            step_fn(p, pf, s, sfs, observation_vector, action_vector)
            out[k, b] = action_vector
    # the ABI step returns whole action vectors, so every channel counts as written.
    written_flags = np.ones((K, len(vec.packing_act_rows)), dtype=bool)
    return _validation_replay_result(vec, out, written_flags)


# count differing action elements on the selected written channels.
# return the count and first mismatch with edge, tick, world, channel, index, and recorded/replayed values.
# written defaults to the recording's channel mask.
# axes - K = recorded controller edges, B = worlds.
def validation_compare_actions(
    vec: VectorStream,  # vec = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    act: np.ndarray,  # act = actions (codes) - replayed action vectors, shape (K, B, act_size) - type int64 ndarray
    written: np.ndarray | None = None,  # written = flags (1) - written-channel mask, shape (K, n_act_fields), or None for the recording's - type bool ndarray or None
) -> tuple[
    int,  # return[0] = mismatches (1) - differing action elements on written channels - type int scalar
    dict | None,  # return[1] = first (1) - first difference with edge, tick, world, channel, index and values, or None - type dict or None
]:
    act = np.asarray(act, dtype=np.int64)
    # the replayed actions must have the recorded shape.
    if act.shape != vec.act.shape:
        raise VectorError(f"action shape {act.shape} != recorded {vec.act.shape}")
    # default to the recording's written mask.
    written_flags = vec.written if written is None else np.asarray(written, bool)
    mask = np.zeros(vec.act.shape, dtype=bool)
    # spread each channel's per-edge written flag over worlds and the channel's offset to offset + size words.
    for j, r in enumerate(vec.packing_act_rows):
        # broadcast the (K,) flags over worlds and the channel's words.
        mask[:, :, r["offset"]:r["offset"] + r["size"]] = written_flags[:, j][:, None, None]
    # count differences only on written channels.
    differences = (act != vec.act) & mask
    mismatch_count = int(differences.sum())
    # with no difference there is no first mismatch to report.
    if not mismatch_count:
        return (
            0,
            None,
        )
    # the first difference in edge, world, element order.
    k, b, i = (int(x) for x in np.argwhere(differences)[0])
    channel = next(r for r in vec.packing_act_rows if r["offset"] <= i < r["offset"] + r["size"])
    return (
        mismatch_count,
        {"k": k, "tick": int(vec.ticks[k]), "b": b, "channel": channel["name"], "index": i - channel["offset"],
         "recorded": int(vec.act[k, b, i]), "replayed": int(act[k, b, i])},
    )


# compare replayed actions on channels written in the recording.
# warn if replay writes a different channel set.
# retain its written flags in the result, while using the recorded mask for the action comparison.
# axes - K = recorded controller edges, B = worlds.
def _validation_replay_result(
    vec: VectorStream,  # vec = stream (1) - recorded controller-edge arrays and their interface - type VectorStream
    out: np.ndarray,  # out = actions (codes) - replayed action vectors, shape (K, B, act_size) - type int64 ndarray
    wr: np.ndarray,  # wr = flags (1) - replay written-channel flags, shape (K, n_act_fields) - type bool ndarray
) -> (
    ReplayResult  # result = result (codes) - replayed actions and their comparison - type ReplayResult
):
    # warn when replay writes other channels, since only recorded channels are compared.
    if not np.array_equal(wr, vec.written):
        warnings.warn("the replayed controller returned other channels than the recorded one; only channels "
                      "written in the recording are compared", stacklevel=3)
    n, first = validation_compare_actions(vec, out)
    return ReplayResult(act=out, written=wr, mismatches=n, first=first)
