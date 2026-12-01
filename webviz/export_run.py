"""Build an offline replay from one world in a saved experiment."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

TEMPLATE = Path(__file__).with_name("site") / "saved-run.html"
PLACEHOLDER = '<script type="application/json" id="record">null</script>'


def json_values(dataset):
    # A missing or undefined physical value appears as a gap in the chart.
    values = np.asarray(dataset)
    return np.where(np.isfinite(values), values.astype(object), None).tolist()


def read_world(folder, case_name, world, list_cases=False):
    manifest = json.loads((folder / "manifest.json").read_text())
    cases = manifest["cases"]
    with h5py.File(folder / "trace.h5", "r") as saved:
        if saved.attrs.get("schema") != "mrm.trace/1":
            raise ValueError("unsupported trace schema")
        for key in ("run_id", "experiment_hash"):
            if saved.attrs.get(key) != manifest[key]:
                raise ValueError(f"trace.h5 and manifest.json disagree on {key}")
        if list_cases:
            for name, case in cases.items():
                count = case["manifest_inputs"]["batch"]
                records = saved.get("trace/" + name.replace("/", "|"))
                print(f"{name}: worlds 0–{count - 1}, {len(records) if records else 0} records")
            return
        if case_name is None and len(cases) == 1:
            case_name = next(iter(cases))
        if case_name not in cases:
            raise ValueError("choose --case from: " + ", ".join(cases))
        case = cases[case_name]
        inputs = case["manifest_inputs"]
        if not 0 <= world < inputs["batch"]:
            raise ValueError(f"--world must be a case-local index from 0 to {inputs['batch'] - 1}")
        path = case_name.replace("/", "|")
        traces = saved.get(f"trace/{path}")
        if not traces:
            raise ValueError("this case has no trace; set experiment.record and run it again")
        channels = {}
        for name, record in traces.items():
            times, values = record["t_s"], record["value"]
            if values.shape != (len(times), inputs["batch"], inputs["n_rings"]):
                raise ValueError(f"{name} has unexpected trace dimensions {values.shape}")
            if len(times):
                channels[name] = {"t_s": times[:].tolist(), "value": json_values(values[:, world, :])}
        if not channels:
            raise ValueError("no recording window finished; reduce the record decimation or extend the run")
        metrics = saved[f"metrics/{path}"]
        names = ("mean_reloma", "max_abs_lock_error_pm", "lock_reference_pm", "locked_final",
                 "bits", "ber_mean", "ber_windows", "max_window_ber")
        ring_metrics = {name: json_values(metrics[name][world, :]) for name in names if name in metrics}
        # Older engines wrote zero for an unobserved peak. A positive window count and traffic are prerequisites.
        if "max_window_ber" in ring_metrics:
            for ring in range(inputs["n_rings"]):
                has_windows = "ber_windows" in ring_metrics and (ring_metrics["ber_windows"][ring] or 0) > 0
                has_bits = "bits" in ring_metrics and (ring_metrics["bits"][ring] or 0) > 0
                if not (has_windows and has_bits):
                    ring_metrics["max_window_ber"][ring] = None
    return dict(run_id=manifest["run_id"], experiment_hash=manifest["experiment_hash"],
                name=manifest["name"], case=case_name, world=world, batch=inputs["batch"],
                first_world=case.get("meta", {}).get("first_world"), n_rings=inputs["n_rings"],
                scenario=inputs["scenario"], controller=inputs["controller"], dt_s=inputs["dt_s"],
                duration_s=inputs["duration_s"], score_from_s=inputs["score_from_s"],
                reference=inputs["metrics_settings"]["lock_reference"], self_reference=case.get("self_reference"),
                ber_window_s=inputs["metrics_settings"].get("ber_sample_period_s"), channels=channels, metrics=ring_metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="folder containing manifest.json and trace.h5")
    parser.add_argument("--list", action="store_true", help="show case names, world indices and record counts")
    parser.add_argument("--case", help="case name (required when the run contains several cases)")
    parser.add_argument("--world", type=int, default=0, help="zero-based world within this case (default 0)")
    parser.add_argument("--out", type=Path, help="HTML output (default: replay-CASE-WORLD.html in the run folder)")
    args = parser.parse_args()
    try:
        data = read_world(args.run_dir, args.case, args.world, args.list)
        if args.list:
            return
        output = args.out or args.run_dir / f"replay-{data['case'].replace('/', '_')}-{args.world}.html"
        if output.suffix.lower() != ".html" or output.resolve() == TEMPLATE.resolve():
            raise ValueError("choose an .html output file separate from the replay template")
        # Escaping '<' keeps experiment names from ending the embedded data element.
        payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        template = TEMPLATE.read_text()
        if template.count(PLACEHOLDER) != 1:
            raise ValueError("the replay template has no unique data placeholder")
        output.write_text(template.replace(PLACEHOLDER, PLACEHOLDER.replace("null", payload)))
        print(output)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"replay: {error}\n")


if __name__ == "__main__":
    main()
