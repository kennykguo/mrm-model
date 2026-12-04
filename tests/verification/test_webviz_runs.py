import json

import h5py
import numpy as np
import pytest

from webviz import run_browser as reader


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setenv("MRM_RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(reader, "RUNS", tmp_path)
    path = tmp_path / "campaign" / "run"
    path.mkdir(parents=True)
    inputs = {"batch": 2, "n_rings": 2, "start": "cold"}
    manifest = {
        "run_id": "test",
        "experiment_hash": "abc",
        "cases": {"main": {"manifest_inputs": inputs}},
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    scores = {
        "locked_final": [[True, True], [False, True]],
        "wrong_line_final": [[True, False], [False, False]],
        "max_window_ber": [[0, 0], [0, 0]],
        "bits": [[100, 100], [100, 100]],
        "ber_windows": [[1, 0], [0, 0]],
    }
    (path / "metrics.json").write_text(json.dumps({"cases": {"main": scores}}))
    return path


def test_scores_without_a_trace(archive):
    [row] = reader.catalog()
    assert row["outcome"] == "0/2 banks fully locked"
    detail = reader.extract({"id": row["id"], "ring": 1})
    assert detail["assigned"] == [1, 1]
    assert detail["channels"] == []
    assert detail["scores"]["max_window_ber"] is None
    assert reader.extract({"id": row["id"]})["scores"]["max_window_ber"] == 0
    with pytest.raises(ValueError):
        reader.safe_folder("../")


def test_trace_axes_and_identity(archive):
    with h5py.File(archive / "trace.h5", "w") as trace:
        trace.attrs.update(run_id="test", experiment_hash="abc")
        signal = trace.create_group("trace/main/reloma@1:mean")
        signal["t_s"] = [0.001, 0.002]
        signal["value"] = np.arange(8).reshape(2, 2, 2)
        final = trace.create_group("truth_final/main")
        for name in ("t_ring_k", "p_chip_w", "t_obs"):
            final[name] = [[0, 1], [2, 3]]
        final["tick"] = 2
    query = {"id": "campaign/run", "world": 1, "ring": 0}
    detail = reader.extract(query)
    assert detail["final"] == {"t_ring_k": 2, "tick": 2}
    assert detail["lines"] == {"p_chip_w": [2, 3]}
    assert detail["temperatures"] == [2, 3]
    assert reader.extract({**query, "series": "reloma@1:mean"})["y"] == [2, 6]
    bank = reader.extract({**query, "series": "reloma@1:mean", "scope": "bank"})
    assert bank["t"] == [0.001, 0.002]
    assert bank["y"] == [[2, 3], [6, 7]]
    with h5py.File(archive / "trace.h5", "r+") as trace:
        trace.attrs["run_id"] = "another run"
    assert reader.extract(query)["channels"] == []


@pytest.mark.parametrize("kind", ["quasi_static", "locked_steady_state"])
def test_survey_point_uses_temperature_bias_world_and_ring(archive, kind):
    path = archive / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["kind"] = kind
    del manifest["cases"]["main"]["manifest_inputs"]["n_rings"]
    path.write_text(json.dumps(manifest))
    with h5py.File(archive / "trace.h5", "w") as trace:
        trace.attrs.update(run_id="test", experiment_hash="abc")
        grid = trace.create_group(kind + "/main")
        grid["ambient_c"] = [20, 30]
        grid["bias_v"] = [1, 2]
        grid["heater_code"] = np.arange(16).reshape(2, 2, 2, 2)
        grid["supply_scale"] = np.arange(8).reshape(2, 2, 2)
    point = reader.extract(
        {"id": "campaign/run", "ambient": 1, "bias": 0, "world": 1, "ring": 1}
    )["grid"]
    assert point["readings"] == {"heater_code": 11}
    assert point["bank"] == {"supply_scale": 5}


def test_only_verified_scenario_windows_are_shown():
    from mrm.scenarios.registry import assembly_scenario_from_config

    config = {
        "scenario": {
            "stack": ["squelch", "fibre_loss_step"],
            "params": {"squelch": {"rings": [1], "t_on_s": 0.002}},
        }
    }
    identity = assembly_scenario_from_config(config).helper_scenario_fingerprint()
    plan = reader.programmed_inputs(config, identity, 0)
    assert [w["signal"] for w in plan["windows"]] == [
        "data.swing_scale",
        "optical.input_loss_delta_db",
    ]
    assert plan["windows"][0]["elements"] == (1,)
    assert plan["windows"][0]["start"] == 0.002
    assert reader.programmed_inputs(config, "other", 0) is None
    assert (
        reader.programmed_inputs(
            {"scenario": {"name": "external:builder"}}, identity, 0
        )
        is None
    )


def test_bus_oma_marker_predicts_recorded_ber_for_each_ring():
    from math import erfc, sqrt

    receiver = dict(link_transmission=0.5, q_ref=6, ber_floor=0, oma_sensitivity_uw=50)
    hardware = {"rx_sensitivity_oma_w": [[50e-6, 60e-6]]}
    settings = {"ber_limit": 1e-8}
    inputs = dict(metrics_settings=settings, bank_inputs={"fabricated_hardware": {"datapath": hardware}})
    meta = dict(n_rings=2, devices={"datapath": receiver})
    manifest = {"cases": {"nominal": {"manifest_inputs": inputs}}}
    targets = reader.receiver_oma_targets(meta, manifest)
    for bus, sensitivity in zip(targets, (50, 60), strict=True):
        q = receiver["q_ref"] * bus * receiver["link_transmission"] / sensitivity
        assert 0.5 * erfc(q / sqrt(2)) == pytest.approx(settings["ber_limit"], rel=1e-12, abs=0)
    hardware["rx_sensitivity_oma_w"] = [[None, None]]
    assert reader.receiver_oma_targets(meta, manifest) == pytest.approx([targets[0]] * 2)
    receiver["ber_floor"] = 1e-6
    assert reader.receiver_oma_targets(meta, manifest) is None
