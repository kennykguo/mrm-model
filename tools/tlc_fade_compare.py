"""Run the earlier and newer heater controllers with the same disturbance and seeds.

From the repository root, run `python -m tools.tlc_fade_compare`. Use
`--repeat` for the timing and noise checks and `--corners` for the thermal
alternatives. Every completed comparison has its own run directory.
"""
import argparse
import json
from pathlib import Path

import yaml

from tools import tlc_matrix, tlc_report, tlc_run

EXPERIMENTS = Path("experiments")
CONTROLLERS = ("tlc_arm2", "tlc_software_strict_aligned_thermal_fade")


def comparison_cases(repeat, corners):
    """Yield the experiment, extra settings, thermal preset, and controller knowledge."""
    for case in ("steady_tlc_faithful", "xpu_step_tlc", "nearby_heater_cycle_tlc", "monitor_heater_cycle_tlc",
                 "laser_drift_tlc", "power_step_tlc", "squelch_tlc", "fallback_tlc",
                 "ext_common_aggressor_tlc", "ext_kick_tlc", "ext_pd_fault_tlc",
                 "cold_tlc", "cold_campaign_tlc", "aligned_one_db", "hotspot_and_fade"):
        yield case, [], None, "corner"

    if repeat:
        for seed in range(3):
            for delay_us in (0, 30, 80):
                if seed or delay_us:
                    yield "aligned_one_db", [f"experiment.seeds.noise={seed}",
                                             f"scenario.params.t_s={(10000 + delay_us) / 1e6}"], None, "corner"
        for case, count in (("monitor_heater_cycle_tlc", 5), ("power_step_tlc", 3)):
            for seed in range(1, count):
                yield case, [f"experiment.seeds.noise={seed}"], None, "corner"

    if corners:
        matrix = yaml.safe_load((EXPERIMENTS / "reference-matrix.yaml").read_text())
        for experiment, _, _, corner, knowledge in tlc_matrix.expand_corners(matrix, {"tlc_arm2"}):
            case = Path(experiment).stem.removeprefix("reference-").replace("-", "_")
            yield case, [], corner, knowledge
            if repeat and corner == "lightmatter_2026_eight_ring_transmitter_slow_heat_response" and case == "nearby_heater_cycle_tlc":
                for seed in (1, 2):
                    yield "nearby_heater_cycle_tlc", [f"experiment.seeds.noise={seed}"], corner, knowledge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--corners", action="store_true")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/tlc-fade-comparison"))
    args = parser.parse_args()
    paths = []
    for case, extra, corner, knowledge in comparison_cases(args.repeat, args.corners):
        path = EXPERIMENTS / ("reference-" + case.replace("_", "-") + ".yaml")
        # Keep the cold-start mode and injected faults when switching controllers.
        params = dict(yaml.safe_load(path.read_text())["controller"].get("params") or {})
        params.pop("core", None)
        for controller in CONTROLLERS:
            overrides = [f"controller.name={controller}", f"controller.params={json.dumps(params)}", *extra]
            directory = tlc_run.run_with_telemetry(
                str(path), str(args.runs_dir), overrides, tlc_matrix.corner_alts(corner) if corner else None,
                {"corner": corner} if corner else None, knowledge=knowledge,
            )
            paths.append(str(directory))
    return tlc_report.main([*paths, "--out", str(args.runs_dir / "results.md")])


if __name__ == "__main__":
    raise SystemExit(main())
