"""The nominal recording written by mrm run. Every physical quantity comes from this trajectory."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from mrm.scenarios.signals import SIGNALS
from mrm.sim.experiments.case_inputs import helper_case_controller_ticks
from mrm.sim.manifest import packing_json_value
from . import derived
from . import generate as plots


def bank_inputs(plant):
    """Keep the sampled inputs and fabrication draws beside each batch's per-ring scores."""
    pp = plant.pp
    reset_inputs = plant.scen_arrays.assembly_disturbance_frame(ticks=np.array([0])).signals
    return {
        "programmed_at_reset": {k: v[0] for k, v in reset_inputs.items()},
        "seeds": pp.seeds, "uncertainty": pp.world, "choices": pp.world_choices,
        "geometry_nm": pp.diagnostics.get("geometry_draws_nm", {}),
        "realized_si": {k: v for k, v in pp.values.items() if isinstance(v, np.ndarray)},
        "resonance_m": pp.optics.lambda_res_cold_m,
        "fabricated_hardware": {
            group: {key: value for key, value in vars(getattr(pp, group)).items()
                    if isinstance(value, np.ndarray) and value.ndim >= 2 and value.shape[0] == pp.batch}
            for group in ("optics", "heater", "monitor", "bias_dac", "junction", "laser", "datapath")
        },
    }


def recording_clock(ticks, sample, scenario, dt):
    """Use complete, equal windows. Save maps throughout the run and on both sides of event boundaries."""
    units = ticks // sample
    divisors = {v for i in range(1, math.isqrt(units) + 1) if units % i == 0 for v in (i, units // i)}
    frames = min((n for n in divisors if n > 1 or units == 1), key=lambda n: (abs(math.log(n / min(units, 240))), n))
    width = ticks // frames
    keys = set(np.linspace(0, frames - 1, min(frames, 64), dtype=int))
    for component in scenario.helper_all_disturbances:
        speed = scenario.time_compression if component.slow else 1.0
        for edge in (component.t0_s, component.t1_s):
            if math.isfinite(edge) and 0 <= edge / speed <= ticks * dt:
                index = int(math.floor(edge / speed / dt / width))
                keys.update(i for i in (index - 1, index, index + 1) if 0 <= i < frames)
    return width, np.array(sorted(keys), dtype=int)


def prepare_replay(exp, case, cfg, scenario, ticks, dt):
    """Attach the recorder to this plant only. A reference or another concurrent run keeps its own plant."""
    period = helper_case_controller_ticks(cfg)
    score = round((exp.helper_extension_option("score_from_s") or 0) / dt)
    sample = math.gcd(plots.SAMPLE, period, ticks, score)
    if cfg.helper_device_value("controller_interface.tick_jitter_s", 0) or cfg.helper_device_value("metrics.lock_reference") == "oracle":
        sample = 1
    width, keys = recording_clock(ticks, sample, scenario, dt)
    stamps = (keys + 1) * width
    tap = plots._Tap([0, *stamps], width, sample)

    class RecordedPlant(plots._TapPlant):
        pass

    RecordedPlant.tap = tap
    source = exp.source
    authored = yaml.safe_load(source["input_copies"][0]["text"])
    title = (authored.get("meta") or {}).get("description") or exp.helper_experiment_name.replace("_", " ")
    sd = dict(id="nominal", title=title, description=scenario.description or title,
              file=Path(source["path"]).name, overrides=source.get("overrides", []), dec=width)
    record = dict(exp=exp, case=case, cfg=cfg, sd=sd, dt=dt, kidx=keys, ticks=stamps,
                  t_s=np.arange(width, ticks + 1, width, dtype=int) * dt)
    return record, RecordedPlant, plots.records_for(width) + derived.stats_records(sample)


def timeline_events(record):
    """Place each programmed start and end on the simulation clock, including time compression."""
    plan = record["case"].scenario
    for component in plan.helper_all_disturbances:
        scale = plan.time_compression if component.slow else 1
        for seconds, action in ((component.t0_s, "starts"), (component.t1_s, "ends")):
            time = seconds / scale
            if 0 <= time <= record["t_s"][-1]:
                yield time, f"{component.label or component.signal} {action}"


def population_summary(res):
    """Reduce only the sampled banks. Count a bank as locked when every ring is on its assigned line."""
    locked = []
    changes = {}
    for case in res.cases.values():
        if case.group != "mc":
            continue
        scores = case.metrics
        correct = np.asarray(scores["locked_final"], bool) & ~np.asarray(scores["wrong_line_final"], bool)
        locked.extend(correct.all(axis=1).tolist())
        bank = case.manifest_inputs["bank_inputs"]
        for group in ("uncertainty", "geometry_nm", "programmed_at_reset", "realized_si"):
            for key, array in bank[group].items():
                values = np.asarray(array)
                if values.dtype.kind not in "ifub" or not values.size:
                    continue
                if values.ndim == 0 or values.shape[0] != len(correct):
                    continue
                rows = values.reshape(len(correct), -1)
                bounds = changes.setdefault((group, key), [rows[0].copy(), rows[0].copy()])
                bounds[0] = np.fmin(bounds[0], rows.min(axis=0))
                bounds[1] = np.fmax(bounds[1], rows.max(axis=0))
    names = next((c.manifest_inputs["bank_inputs"]["choices"] for c in res.cases.values() if c.group == "mc"), {})
    variation = []
    for (group, key), (low, high) in changes.items():
        if np.any(high > low):
            choices = names.get(key)
            entry = dict(group=group, name=key, minimum=float(np.nanmin(low)), maximum=float(np.nanmax(high)))
            if choices:
                observed = sorted({int(i) for c in res.cases.values() if c.group == "mc"
                                   for i in c.manifest_inputs["bank_inputs"]["uncertainty"][key]})
                entry["choices"] = [choices[i] for i in observed]
            variation.append(entry)
    return dict(sampled_banks=len(locked), all_rings_locked=sum(locked), varied=variation,
                quantiles=res.summary.get("quantiles", {}))


def write_replay(directory, exp, res, manifest):
    """Publish the same six rich data files for the nominal bank of a single run or Monte Carlo study."""
    case = res.cases["nominal" if res.kind == "mc" else "main"]
    record = case.replay
    record["cr"] = case
    plant, cfg = record["plant"], record["cfg"]
    cap, _ = plots.capture_thermal_inputs(cfg, seeds=exp.helper_experiment_seeds)
    checks = {"nominal": {}}
    maps = plots.ThermalMap(cap, plant.sys, checks)
    spec = plots.Spectra(plant.pp)
    record["bias_range_v"] = tuple(float(cfg.helper_device_value("ring.bias_dac." + k)) for k in ("v_min_v", "v_max_v"))
    scenario = plots.scenario_json(record)
    spectra = plots.spectra_json(record, spec, checks)
    heat = plots.thermal_json(record, maps, checks)
    devices = plots.devices_json(record, spec, checks)
    stats = derived.stats_json(record, scenario, devices, spectra, checks)
    record["junction"] = stats["junction"]
    meta = plots.meta_json(manifest["created_utc"], [record], cap, plant.pp, plant.sys, spec)
    setup = exp.source["formats"]
    meta.update(preset=setup["device"], git_commit=manifest["git"]["commit"],
                tracked_files_modified=manifest["git"]["dirty"], generator="mrm run",
                setup_version=setup["setup_version"], export_version=setup["export_version"],
                run_id=manifest["run_id"], experiment_hash=manifest["experiment_hash"])
    meta["files"] = {}
    meta["lasers"]["grid_ghz"] = (float(np.diff(plant.pp.laser.line_freq_hz[0]).mean()) / 1e9
                                  if plant.L > 1 else None)
    scenario["preset"] = setup["device"]
    scenario["plain_description"] = record["sd"]["description"]
    from .timeline import record_programmed_inputs
    scenario["inputs"] = record_programmed_inputs(plant, record, scenario["inputs"])
    scenario["events"] += [{"t_s": t, "label": label} for t, label in timeline_events(record)]
    scenario["events"].sort(key=lambda item: item["t_s"])
    scenario["initial"] = {"t_s": 0, "start": case.manifest_inputs["start"],
                           "heater_codes": plots.jint(plant.dev[0]["he_reg"]),
                           "monitor_codes": plots.jint(plant.dev[0]["monitor_code"])}
    # The map starts at zero thermal rise for a cold bank, or at its settled source powers for a warm bank.
    initial = (maps.sys.physics_steady_state(np.asarray(plant.u_rows[:1]))[0]
               if np.any(plant.x_reset) else np.zeros(maps.sys.helper_lag_count))
    initial_obs = np.zeros(maps.sys.helper_observer_count)
    plots.thermal.physics_write_observer_temperatures_for_world(initial, maps.sys.obs_ptr, 0.0, initial_obs)
    heat["initial_rise_k"] = plots.js(initial_obs[maps.idx_grid].reshape(heat["grid"]["ny"], heat["grid"]["nx"]), 5)
    scenario["criteria"] = res.summary.get("criteria", [])
    scenario["population"] = population_summary(res)
    units = {s.name: s.unit for s in SIGNALS}
    for entry in scenario["population"]["varied"]:
        group, name = entry["group"], entry["name"]
        if group == "realized_si":
            from mrm.params.units import helper_split_unit_suffix
            entry["unit"] = helper_split_unit_suffix(name)[1].helper_si_label
        elif group == "uncertainty":
            rule = cfg.uncertainty[name].fields
            entry["unit"] = rule.get("unit") or ("factor" if rule.get("mode") == "scale" else "")
        else:
            entry["unit"] = "nm" if group == "geometry_nm" else units.get(name, "")
    scenario["sampling"] = {"uncertainty": exp.helper_device_value("experiment.uncertainty"),
                            "fabrication": exp.helper_device_value("experiment.variation"), "seeds": manifest["seeds"]}
    first = plant.first_control
    scenario["first_update"] = first if case.manifest_inputs["controller"] is not None else None
    width = record["sd"]["dec"]
    reloma = plots.RecordSpec("reloma", width, "mean").packing_record_key
    scenario["rings"]["reloma_ratio"] = plots.js(case.trace[reloma]["value"][:, 0, :], 8)
    scenario["units"]["reloma_ratio"] = "fraction"
    scenario["reducers"]["reloma_ratio"] = "mean"
    scenario["recorded_case"] = case.label
    fields = {"scenario": scenario, "spectra": spectra, "thermal": heat, "devices": devices, "stats": stats}
    validate_replay(record, fields, plant.N, exp.helper_monte_carlo_count or 0)
    folder = directory / "replay"
    for key, value in fields.items():
        plots.write_json(folder / f"{key}_nominal.json", packing_json_value(value))
    plots.write_json(folder / "meta.json", packing_json_value(meta))
    case.replay = None
    plant.tap.plants.clear()
    return {"case": case.label, "meta": "replay/meta.json", "frames": len(scenario["t_s"]),
            "maps": len(heat["t_s"]), "sample_ticks": plant.tap.sample}


def validate_replay(record, fields, rings, sampled_banks):
    """Check required axes and timestamps in memory before the manifest makes this run visible."""
    scenario, heat = fields["scenario"], fields["thermal"]
    times, keys = scenario["t_s"], scenario["key_frames"]
    if not times or len(times) != len(record["t_s"]) or np.any(np.diff(times) <= 0):
        raise ValueError("nominal frame times must increase")
    if keys[0] != 0 or keys[-1] != len(times) - 1 or sorted(set(keys)) != keys:
        raise ValueError("snapshot frames must cover the nominal run in order")
    for key in ("spectra", "thermal"):
        if fields[key]["frames"] != keys or fields[key]["t_s"] != [times[i] for i in keys]:
            raise ValueError(f"{key} uses a different recording clock")
    for _, _, name, _, _ in plots.TRACE:
        if np.shape(scenario["rings"][name]) != (len(times), rings):
            raise ValueError(f"{name} needs one value per frame and ring")
    if np.shape(heat["rise_k"]) != (len(keys), heat["grid"]["ny"], heat["grid"]["nx"]):
        raise ValueError("each snapshot needs a full temperature map")
    if np.shape(heat["initial_rise_k"]) != (heat["grid"]["ny"], heat["grid"]["nx"]):
        raise ValueError("the starting state needs a full temperature map")
    settings = record["cr"].manifest_inputs["warm_start"]["heater_code"]
    if settings is not None and not np.array_equal(np.asarray(settings).reshape(-1, rings)[0], scenario["initial"]["heater_codes"]):
        raise ValueError("the recorded reset registers do not match the bank's starting heater settings")
    if {s["name"] for s in scenario["inputs"]["signals"]} != {s.name for s in SIGNALS}:
        raise ValueError("the recording must account for every scenario input")
    for name in ("thru0_db", "thru1_db", "drop_db"):
        points = fields["spectra"]["grid"]["points"]
        if np.shape(fields["spectra"][name]) != (len(keys), rings, points):
            raise ValueError(f"{name} must cover every snapshot, ring and wavelength offset")
    if fields["devices"]["t_s"] != times or not fields["stats"]["quantities"]:
        raise ValueError("device traces and statistics must accompany the ring trace")
    if scenario["population"]["sampled_banks"] != sampled_banks:
        raise ValueError("sampled bank count does not match the experiment")
