"""A replay must follow the real controller run and keep random draws out of its nominal baseline."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from mrm.sim import experiment
from viewer import run_browser


def definition(tmp_path, kind="run", controller="pi_lock_c"):
    setup = {"setup_version": "v1", "export_version": "v2", "device": "lightmatter_2026_eight_ring_transmitter",
             "meta": {"name": "heater_step", "kind": "experiment"},
             "scenario": {"name": "aggressor_direct", "params": {"power_w": .01, "t0_s": .0001}},
             "controller": {"name": controller}, "experiment": {"kind": kind, "duration_s": .0004,
             "start": "cold", "n_threads": 1, "uncertainty": "nominal", "variation": "off"}}
    if kind == "mc":
        setup["experiment"].update(n_mc=2, uncertainty="sample", variation="sample")
    path = tmp_path / (kind + ".yaml")
    path.write_text(yaml.safe_dump(setup))
    return path


@pytest.mark.parametrize("controller", ["pi_lock_c", "pi_lock"])
def test_recording_preserves_controller_scores(tmp_path, controller):
    source = definition(tmp_path, controller=controller)
    plain = experiment.io_run_experiment(source, write=False)
    saved = experiment.io_run_experiment(source, runs_dir=tmp_path)
    for key, v in plain.metrics.items():
        if isinstance(v, np.ndarray):
            np.testing.assert_array_equal(v, saved.metrics[key], err_msg=key)
    replay = Path(saved.run_dir, "replay")
    scn = json.loads((replay / "scenario_nominal.json").read_text())
    thermal = json.loads((replay / "thermal_nominal.json").read_text())
    assert scn["initial"]["heater_codes"] == [0] * 8
    assert len(scn["inputs"]["signals"]) == 18
    assert thermal["t_s"][-1] == pytest.approx(.0004, abs=1e-18, rel=0)
    assert np.shape(thermal["rise_k"]) == (len(thermal["t_s"]), 50, 120)
    assert saved.manifest["setup_version"] == "v1" and saved.manifest["export_version"] == "v2"


def test_sampled_population_and_nominal_are_separate(tmp_path, monkeypatch):
    single = experiment.io_run_experiment(definition(tmp_path), write=False)
    mc = experiment.io_run_experiment(definition(tmp_path, "mc"), runs_dir=tmp_path)
    np.testing.assert_array_equal(mc.cases["nominal"].metrics["ber_mean"], single.metrics["ber_mean"])
    assert len(mc.summary["world_summary"]["unlocked_rings"]) == 2
    assert mc.cases["worlds"].trace is None
    monkeypatch.setattr(run_browser, "RUNS", tmp_path)
    monkeypatch.setenv("MRM_RUNS_DIR", str(tmp_path))
    query = {"id": mc.run_dir.name, "asset": "scenario_nominal.json"}
    population = run_browser.extract(query)["population"]
    assert population["sampled_banks"] == 2 and population["varied"]
    with pytest.raises(ValueError, match="Unknown replay file"):
        run_browser.extract({**query, "asset": "../manifest.json"})


def test_unknown_export_and_inherited_scenario_rejected(tmp_path):
    path = definition(tmp_path)
    original = path.read_text()
    path.write_text(original.replace("export_version: v2", "export_version: v9"))
    with pytest.raises(ValueError, match="export_version"):
        experiment.io_load_experiment(path)
    path.write_text(original + "extends: lightmatter_2026_eight_ring_transmitter\n")
    with pytest.raises(ValueError, match="one device preset"):
        experiment.io_load_experiment(path)

def test_active_experiments_are_standalone():
    root = Path(experiment.__file__).resolve().parents[2]
    files = sorted((root / "experiments").glob("*.yaml"))
    assert files
    for path in files:
        authored = yaml.safe_load(path.read_text())
        assert authored["setup_version"] == "v1" and authored["export_version"] == "v2", path
        assert "extends" not in authored and authored["device"] and authored["scenario"], path
        setup = experiment.io_load_experiment(path)
        assert setup.helper_experiment_kind in {"run", "mc"}, path
        assert experiment.assembly_run_estimate(setup)["cases"], path
