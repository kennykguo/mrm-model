"""Read experiments for the replay's run picker, charts and scores."""

import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("MRM_RUNS_DIR", ROOT / "runs")).resolve()


def load_json(path):
    return json.loads(path.read_text())


def git(*args):
    result = subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True
    )
    return result.returncode, result.stdout.strip()


@lru_cache()
def version(commit, dirty):
    if (
        dirty
        or not isinstance(commit, str)
        or not re.fullmatch(r"[0-9a-f]{40}", commit)
    ):
        return "Version unknown"
    if git("merge-base", "--is-ancestor", commit, "HEAD")[0]:
        return "Version unknown"
    # A documentation-only commit does not date the model. Compare committed simulator source.
    diff = git("diff", "--quiet", commit, "HEAD", "--", "mrm")[0]
    return {0: "Matches checked-in model", 1: "Earlier model"}.get(
        diff, "Version unknown"
    )


def roots():
    yield "", RUNS
    if "MRM_RUNS_DIR" in os.environ:
        return
    code, listing = git("worktree", "list", "--porcelain", "-z")
    if code:
        return
    for entry in listing.split("\0"):
        if entry.startswith("worktree "):
            checkout = Path(entry.removeprefix("worktree "))
            path = (checkout / "runs").resolve()
            if path != RUNS and path.is_dir():
                yield f"checkout:{checkout}:", path


def bank_locks(scores, rings):
    counts = []
    for locked, wrong in zip(
        scores.get("locked_final", []), scores.get("wrong_line_final", [])
    ):
        if (
            len(locked) == rings == len(wrong)
            and None not in locked
            and None not in wrong
        ):
            counts.append(sum(bool(a) and not b for a, b in zip(locked, wrong)))
        else:
            counts.append(None)
    return counts


def outcome(path, cases):
    try:
        records = load_json(path / "metrics.json").get("cases", {})
        results = []
        for name, case in cases.items():
            size = case.get("manifest_inputs", {}).get("n_rings")
            results.extend(
                (value, size)
                for value in bank_locks(records.get(name, {}), size)
                if value is not None
            )
        if len(results) == 1:
            count, rings = results[0]
            return f"{count}/{rings} rings locked"
        if results:
            full = sum(count == rings for count, rings in results)
            return f"{full}/{len(results)} banks fully locked"
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return None


def catalog():
    rows = []
    for prefix, root in roots():
        for folder, _, files in os.walk(root):
            if "manifest.json" not in files:
                continue
            path = Path(folder)
            try:
                manifest = load_json(path / "manifest.json")
                cases = manifest.get("cases", {})
                if not isinstance(cases, dict) or not manifest.get("run_id"):
                    continue
                inputs = [c.get("manifest_inputs", {}) for c in cases.values()]
                identity = manifest.get("git") or {}
                rows.append(
                    dict(
                        id=prefix + str(path.relative_to(root)),
                        name=manifest.get("name"),
                        date=manifest.get("created_utc"),
                        kind=manifest.get("kind"),
                        status=manifest.get("status"),
                        passed=manifest.get("passed"),
                        scenarios=sorted(
                            {
                                i["scenario"]
                                for i in inputs
                                if isinstance(i.get("scenario"), str)
                            }
                        ),
                        controllers=sorted(
                            {
                                i.get("controller") or "Open loop"
                                for i in inputs
                                if "controller" in i
                            }
                        ),
                        starts=sorted(
                            {
                                i["start"]
                                for i in inputs
                                if isinstance(i.get("start"), str)
                            }
                        ),
                        export_version=manifest.get("export_version", "v1"),
                        setup_version=manifest.get("setup_version"),
                        cases=len(cases),
                        outcome=outcome(path, {k: v for k, v in cases.items() if k != "nominal"} or cases),
                        version=version(
                            identity.get("commit"), identity.get("dirty", True)
                        ),
                    )
                )
            except (OSError, ValueError, AttributeError, TypeError):
                continue
    return sorted(rows, key=lambda r: r["date"] or "", reverse=True)


def safe_folder(key):
    for prefix, root in roots():
        if prefix and not key.startswith(prefix):
            continue
        relative = key.removeprefix(prefix)
        if not prefix and not os.environ.get("MRM_RUNS_DIR"):
            relative = relative.removeprefix("primary:")
        if Path(relative).is_absolute():
            continue
        folder = (root / relative).resolve()
        if folder.is_relative_to(root) and (folder / "manifest.json").is_file():
            return folder
    raise ValueError("Run unavailable")


def values(array):
    import numpy as np

    array = np.asarray(array)
    return np.where(np.isfinite(array), array, None).tolist()


def programmed_inputs(config, fingerprint, world):
    if not fingerprint or not config:
        return None
    import math
    from mrm.scenarios.registry import (
        ALIASES,
        assembly_scenario_from_config,
        helper_scenario_names,
    )
    from mrm.scenarios.signals import SIGNALS

    setup = config.get("scenario") or {}
    names = setup.get("stack") or [setup.get("name") or "static"]
    known = set(helper_scenario_names()) | set(ALIASES)
    # A saved file may name an external Python builder. Browsing it must never execute that code.
    if not isinstance(names, list) or any(
        not isinstance(n, str) or n not in known for n in names
    ):
        return None
    try:
        plan = assembly_scenario_from_config(
            {"scenario": setup, "datapath": config.get("datapath") or {}}
        )
        if plan.helper_scenario_fingerprint() != fingerprint:
            return None
        specs = {s.name: s for s in SIGNALS}
        windows = []
        for c in plan.helper_all_disturbances:
            speed = plan.time_compression if c.slow else 1
            amp = values(c.amp)
            if isinstance(amp, list):
                amp = amp[0] if len(amp) == 1 else amp[world]
            windows.append(
                dict(
                    signal=c.signal,
                    level=specs[c.signal].level,
                    elements=c.elements,
                    site=c.site,
                    kind=c.kind,
                    unit=specs[c.signal].unit,
                    absolute=c.absolute,
                    amplitude=amp,
                    start=c.t0_s / speed,
                    end=c.t1_s / speed if math.isfinite(c.t1_s) else None,
                    period=c.period_s / speed,
                    held_before=c.hold_before,
                    held_after=c.hold_after,
                )
            )
        targets = {
            a.site: {
                "Ring used for calibration": a.victim_ring,
                **a.target.packing_target_record(),
            }
            for a in plan.aggressors
            if a.target is not None
        }
        return dict(windows=windows, targets=targets)
    except (ValueError, TypeError, IndexError, KeyError, OverflowError):
        # Older settings can use a different builder signature. Their original setup is still readable.
        return None


def receiver_oma_targets(meta, manifest):
    """Bus-output OMA in µW needed to meet the recorded BER limit at a steady signal level."""
    from math import isfinite
    from statistics import NormalDist

    case = manifest["cases"].get("nominal") or manifest["cases"].get("main", {})
    inputs = case.get("manifest_inputs", {})
    limit = inputs.get("metrics_settings", {}).get("ber_limit")
    receiver = meta.get("devices", {}).get("datapath", {})
    link = receiver.get("link_transmission")
    margin = receiver.get("q_ref")
    floor = receiver.get("ber_floor")
    if not (limit and 0 < limit < 0.5 and link and link > 0 and margin and margin > 0
            and floor is not None and floor <= limit):
        return None
    hardware = inputs.get("bank_inputs", {}).get("fabricated_hardware", {}).get("datapath", {})
    rows = hardware.get("rx_sensitivity_oma_w")
    if not rows or len(rows[0]) != meta.get("n_rings"):
        return None
    # Unset preset values use the receiver's shared default, saved in the replay in µW.
    if any(value is None or not isfinite(value) for value in rows[0]):
        sensitivity = [receiver.get("oma_sensitivity_uw")] * len(rows[0])
    else:
        sensitivity = [value * 1e6 for value in rows[0]]
    # Invert the Gaussian receiver law and undo the loss between the bus and receiver.
    scale = -NormalDist().inv_cdf(limit) / (link * margin)
    return [value * scale if value and isfinite(value) and value > 0 else None for value in sensitivity]


def extract(query):
    if "asset" in query:
        folder = safe_folder(query["id"])
        manifest = load_json(folder / "manifest.json")
        version = manifest.get("export_version", "v1")
        if query["asset"] == "format":
            return {"export_version": version, "setup_version": manifest.get("setup_version"),
                    "status": manifest.get("status"), "name": manifest.get("name"), "kind": manifest.get("kind")}
        if query["asset"] in ("manifest.json", "metrics.json"):
            return load_json(folder / query["asset"])
        if version != "v2":
            raise ValueError(f"Unsupported replay export {version}")
        allowed = {"meta.json", *(f"{group}_nominal.json" for group in ("scenario", "spectra", "thermal", "devices", "stats"))}
        filename = query["asset"]
        if filename not in allowed:
            raise ValueError("Unknown replay file")
        meta = load_json(folder / "replay" / "meta.json")
        if any(meta.get(key) != manifest.get(key) for key in ("run_id", "experiment_hash", "export_version")):
            raise ValueError("Replay identity differs from the run manifest")
        asset = (folder / "replay" / filename).resolve()
        if not asset.is_relative_to(folder):
            raise ValueError("Replay file outside run directory")
        if filename == "meta.json":
            meta["bus_oma_target_uw"] = receiver_oma_targets(meta, manifest)
            return meta
        return load_json(asset)
    import h5py
    import numpy as np
    import yaml

    folder = safe_folder(query["id"])
    m = load_json(folder / "manifest.json")
    cases = m["cases"]
    name = query.get("case") or next(iter(cases), None)
    case = cases.get(name, {})
    i = case.get("manifest_inputs", {})
    batch, rings = int(i.get("batch") or 1), int(i.get("n_rings") or 0)
    world, ring = int(query.get("world", 0)), int(query.get("ring", 0))
    is_survey = m.get("kind") in {"quasi_static", "locked_steady_state"}
    grid = None
    if (
        name is not None
        and name not in cases
        or not 0 <= world < batch
        or ring < 0
        or (not is_survey and ring >= max(1, rings))
    ):
        raise ValueError("Unknown case, world or ring")
    key = (name or "").replace("/", "|")
    series = query.get("series")
    channels = []
    warnings = []
    final = {}
    line_readings = {}
    temperatures = []
    trace = folder / "trace.h5"
    if trace.is_file():
        with h5py.File(trace, "r") as h:
            if h.attrs.get("run_id") != m["run_id"] or h.attrs.get(
                "experiment_hash"
            ) != m.get("experiment_hash"):
                warnings.append("Trace identity could not be verified.")
            else:
                group = h.get(f"{m.get('kind')}/{key}") if is_survey else None
                if group is not None and all(
                    k in group for k in ("ambient_c", "bias_v", "heater_code")
                ):
                    temperatures_c, biases = group["ambient_c"][:], group["bias_v"][:]
                    shape = group["heater_code"].shape
                    if len(shape) != 4 or shape[:3] != (
                        len(temperatures_c),
                        len(biases),
                        batch,
                    ):
                        raise ValueError(
                            "Operating-point grid has different dimensions"
                        )
                    rings = shape[3]
                    a, b = int(query.get("ambient", 0)), int(query.get("bias", 0))
                    if (
                        ring >= rings
                        or not 0 <= a < len(temperatures_c)
                        or not 0 <= b < len(biases)
                    ):
                        raise ValueError("Unknown grid point or ring")
                    readings = {
                        k: values(ds[a, b, world, ring])
                        for k, ds in group.items()
                        if ds.shape == shape
                    }
                    bank = {
                        k: values(ds[a, b, world])
                        for k, ds in group.items()
                        if ds.shape == shape[:3]
                    }
                    grid = dict(
                        ambient=values(temperatures_c),
                        bias=values(biases),
                        a=a,
                        b=b,
                        readings=readings,
                        bank=bank,
                    )
                for record, group in h.get("trace/" + key, {}).items():
                    data, times = group["value"], group["t_s"]
                    if data.shape != (len(times), batch, rings) or len(times) == 0:
                        continue
                    channels.append(record)
                    if series == record:
                        if query.get("scope") == "bank":
                            return dict(t=values(times[:]), y=values(data[:, world, :]))
                        return dict(t=values(times[:]), y=values(data[:, world, ring]))
                for field, data in h.get("truth_final/" + key, {}).items():
                    if field in ("lam_m", "p_chip_w", "p_out_w", "t_obs"):
                        if data.ndim == 2 and data.shape[0] == batch:
                            if field == "t_obs":
                                temperatures = values(data[world])
                            else:
                                line_readings[field] = values(data[world])
                    elif field == "tick" and data.shape == ():
                        final[field] = int(data[()])
                    elif data.shape == (batch, rings):
                        final[field] = values(data[world, ring])
                    elif data.shape == (batch,):
                        final[field] = values(data[world])
    # This sidecar is written for the main case. Never attach it to another case by shape alone.
    sidecar = folder / "tlc_telemetry.npz"
    if name == "main" and len(cases) == 1 and sidecar.is_file():
        import zipfile

        with zipfile.ZipFile(sidecar) as archive:
            telemetry = [
                p[:-4]
                for p in archive.namelist()
                if p.endswith(".npy") and p != "t_s.npy"
            ]
        channels.extend("controller/" + p for p in telemetry)
        if series and series.startswith("controller/") and series in channels:
            with np.load(sidecar, allow_pickle=False) as z:
                data, times = z[series.split("/", 1)[1]], z["t_s"]
                if data.shape != (len(times), batch, rings):
                    raise ValueError("Controller record has different dimensions")
                if query.get("scope") == "bank":
                    return dict(t=values(times), y=values(data[:, world, :]))
                return dict(t=values(times), y=values(data[:, world, ring]))
    if series:
        raise ValueError("Signal was not recorded")

    metrics = (
        load_json(folder / "metrics.json")
        if (folder / "metrics.json").is_file()
        else {}
    )
    scores = metrics.get("cases", {}).get(name, {})
    assigned = bank_locks(scores, rings)

    def selected(v):
        if isinstance(v, dict):
            return {k: selected(x) for k, x in v.items()}
        if isinstance(v, list) and len(v) == batch:
            v = v[world]
            if isinstance(v, list) and len(v) == rings:
                return v[ring]
        return v

    if is_survey:
        # Survey arrays can start with temperature or bias. Preserve their saved axes.
        scores = {k: v for k, v in scores.items() if k != "settings"}
    else:
        scores = {k: selected(v) for k, v in scores.items() if k != "settings"}
    if "max_window_ber" in scores and not (
        scores.get("ber_windows") and scores.get("bits")
    ):
        scores["max_window_ber"] = None
    settings = folder / "experiment.resolved.yaml"
    cfg = yaml.safe_load(settings.read_text()) if settings.is_file() else {}
    world_inputs = {}
    for k, seq in (i.get("world") or {}).items():
        if isinstance(seq, list) and len(seq) == batch:
            value = seq[world]
            choices = (i.get("world_choices") or {}).get(k)
            world_inputs[k] = (
                choices[value]
                if choices and isinstance(value, int) and 0 <= value < len(choices)
                else value
            )
    return dict(
        id=query["id"],
        name=m.get("name"),
        cases=list(cases),
        case=name,
        world=world,
        ring=ring,
        batch=batch,
        rings=rings,
        kind=m.get("kind"),
        start=i.get("start"),
        scenario=i.get("scenario"),
        controller=(i.get("controller") or "Open loop") if "controller" in i else None,
        channels=channels,
        scores=scores,
        final=final,
        lines=line_readings,
        temperatures=temperatures,
        grid=grid,
        assigned=assigned,
        setup=(cfg or {}).get("scenario", {}),
        program=programmed_inputs(cfg, i.get("scenario_fingerprint"), world),
        caseInfo=case.get("meta"),
        population={
            k: v
            for k, v in (cfg or {}).get("experiment", {}).items()
            if k in ("variation", "uncertainty")
        },
        worldInputs=world_inputs,
        seeds=i.get("seeds"),
        controls=i.get("controller_entry"),
        calibration=i.get("aggressor_calibration"),
        hardware={
            key: entry.get("value") if isinstance(entry, dict) else entry
            for block in (
                (cfg or {}).get("array", {}),
                ((cfg or {}).get("ring") or {}).get("heater", {}),
                ((cfg or {}).get("ring") or {}).get("monitor", {}),
            )
            for key, entry in block.items()
            if key
            in {
                "code_min",
                "code_max",
                "heater_supply_current_max_a",
                "heater_total_power_max_w",
                "adc_bits",
                "adc_full_scale_ua",
            }
        },
        diagnostics=selected(i.get("diagnostics")),
        caseNotes=case.get("warnings") or [],
        overrides=i.get("overrides"),
        alternatives=i.get("alts"),
        initialCode=selected((i.get("warm_start") or {}).get("heater_code"))
        if isinstance(i.get("warm_start"), dict)
        else None,
        dt=i.get("dt_s"),
        duration=i.get("duration_s"),
        scoreFrom=i.get("score_from_s"),
        lock=i.get("metrics_settings"),
        passed=m.get("passed"),
        warnings=warnings,
        device=next(
            (
                Path(x["file"]).stem
                for x in reversed((m.get("source") or {}).get("chain", []))
                if "/presets/" in x.get("file", "")
            ),
            None,
        ),
        summary=metrics.get("summary", {}),
        revision=(m.get("git") or {}).get("commit"),
    )


if __name__ == "__main__":
    try:
        result = (
            catalog() if sys.argv[1] == "list" else extract(json.loads(sys.argv[2]))
        )
        try:
            payload = json.dumps(result, allow_nan=False, separators=(",", ":"))
        except ValueError:
            # Some historical metrics use NaN for an undefined score.
            payload = json.dumps(
                json.loads(json.dumps(result), parse_constant=lambda _: None),
                separators=(",", ":"),
            )
        print(payload)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
