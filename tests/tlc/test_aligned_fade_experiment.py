"""The public experiment must run the fade controller and score all eight assigned lines."""

from pathlib import Path

from mrm.sim.experiment import io_run_experiment


def test_one_db_recovery_on_nominal_lightmatter_2026():
    path = Path(__file__).resolve().parents[2] / "experiments/optical-power-drop-tlc.yaml"
    result = io_run_experiment(path, write=False)
    summary = result.summary["world_summary"]
    assert list(summary["unlocked_rings"]) == [0]
    assert list(summary["wrong_line_rings"]) == [0]
    assert summary["excursion_count"][0] > 0
