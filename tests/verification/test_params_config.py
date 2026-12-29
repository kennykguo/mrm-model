"""Checks the config loader mrm.params.config: leaf format, provenance rules, extends, alternatives, overrides,
artefacts and the timing rule.

Read this first
---------------
Most tests start from tests/data/mini.yaml as a dict (``_mini_dict``), break one rule and expect a ConfigError with
a message that names the problem. The rules come from docs/reference/ARCHITECTURE.md ("1. Units, naming, provenance" and
"5. Saved solver tables") and docs/how-to/DESCRIBE-A-DEVICE.md (the "whole ticks" rule):

- every leaf carries value, provenance, generation and source, and a preset never holds a bare number;
- provenance is enforced, and a derived value takes the weakest provenance of its inputs ("printed" is stronger than
  "solver", which is stronger than "assumed");
- an ``extends:`` child that changes a value restates its provenance; a corner preset only selects alternatives;
- every latency and sample period is a whole number of plant ticks;
- a ``from:`` artefact value is checked against the sha256 in its sidecar.
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from mrm.params.config import (ArtefactError, ConfigError, io_load_device, helper_evidence_rank, helper_weakest_evidence, io_read_yaml)

MINI = Path(__file__).resolve().parents[1] / "data" / "mini.yaml"   # the small 4-ring test config


def _mini_dict():
    """A fresh copy of tests/data/mini.yaml as a dict (safe to modify)."""
    return copy.deepcopy(io_read_yaml(MINI.read_text()))


def _write_yaml(tmp_path, name, data):
    """Write data as YAML to tmp_path/name and return the path."""
    p = tmp_path / name
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    return p


def _leaf(v, prov="assumed", gen="none", src="TEST"):
    """A config leaf with its provenance, generation and source."""
    return {"value": v, "provenance": prov, "generation": gen, "source": src}


# --------------------------------------------------------------------------------------------------------------- basics

def test_mini_loads_and_reports():
    cfg = io_load_device(MINI)
    assert cfg.helper_ring_count == 4 and cfg.helper_line_count == 4
    assert cfg.leaves["ring.heater.p_fsr_mw"].provenance == "printed"
    assert cfg.helper_value_in_si("ring.heater.p_fsr_mw") == pytest.approx(25.45e-3)
    assert cfg.helper_value_in_si("ring.optics.resonance_offset_ref_temp_c") == pytest.approx(298.15)
    assert cfg.helper_device_value("fidelity.optics_model") == "exact"           # schema default of a switch
    assert cfg.helper_device_fingerprint() == io_load_device(MINI).helper_device_fingerprint()
    assert yaml.safe_load(cfg.packing_device_yaml())["ring"]["heater"]["p_fsr_mw"]["provenance"] == "printed"


def test_yaml_reads_exponent_without_sign():
    assert io_read_yaml("a: 1.0e6\nb: 1e6\nc: 2") == {"a": 1e6, "b": 1e6, "c": 2}


def test_provenance_ranking():
    assert helper_evidence_rank("printed") < helper_evidence_rank("solver") < helper_evidence_rank("assumed")
    assert helper_evidence_rank("solver(assumed-geometry)") == helper_evidence_rank("assumed")
    assert helper_weakest_evidence(["printed", "literature", "inferred"]) == "literature"
    assert helper_weakest_evidence(["override", "printed"]) == "override"


# ----------------------------------------------------------------------------------------------------- provenance rules

def test_bare_number_in_preset_rejected():
    d = _mini_dict()
    d["ring"]["heater"]["p_fsr_mw"] = 25.45
    with pytest.raises(ConfigError, match="bare value in a preset"):
        io_load_device(d)


def test_bare_number_in_experiment_is_override(tmp_path):
    _write_yaml(tmp_path, "base.yaml", _mini_dict())
    exp = {"extends": "base", "meta": {"kind": "experiment", "name": "e1"},
           "ring": {"optics": {"q_loaded": 4000}}, "experiment": {"duration_s": 0.01}}
    cfg = io_load_device(_write_yaml(tmp_path, "e1.yaml", exp))
    assert cfg.leaves["ring.optics.q_loaded"].value == 4000
    assert cfg.leaves["ring.optics.q_loaded"].provenance == "override"
    assert cfg.helper_device_value("experiment.duration_s") == 0.01
    # like an overrides= value it holds in every world: the q_loaded interval is pinned (it was drawn before)
    from mrm.params.realize import assembly_device_worlds
    assert cfg.uncertainty["q_loaded"].pinned == "override"
    assert np.all(assembly_device_worlds(cfg, 8, 0, variation="off", thermal_hook=None).optics.q_loaded == 4000)


def test_leaf_needs_provenance_generation_source():
    d = _mini_dict()
    d["ring"]["heater"]["r_cold_ohm"] = {"value": 45.4}
    with pytest.raises(ConfigError) as e:
        io_load_device(d)
    assert "no provenance" in str(e.value) and "no generation" in str(e.value) and "no source" in str(e.value)


def test_closed_enums_and_unknown_fields():
    d = _mini_dict()
    d["ring"]["heater"]["r_cold_ohm"] = {"value": 45.4, "provenance": "guessed", "generation": "G27",
                                         "source": "NOWHERE", "units": "ohm"}
    with pytest.raises(ConfigError) as e:
        io_load_device(d)
    msg = str(e.value)
    assert "guessed" in msg and "G27" in msg and "NOWHERE" in msg and "unknown leaf field 'units'" in msg


def test_calibrated_needs_targets_and_private_needs_private_dir():
    d = _mini_dict()
    d["ring"]["heater"]["r_cold_ohm"]["provenance"] = "calibrated"
    with pytest.raises(ConfigError, match="targets"):
        io_load_device(d)
    d["ring"]["heater"]["r_cold_ohm"]["targets"] = ["CAL-3"]
    io_load_device(d)
    d["ring"]["heater"]["r_cold_ohm"]["provenance"] = "private"
    with pytest.raises(ConfigError, match="private"):
        io_load_device(d)


def test_range_and_bounds():
    d = _mini_dict()
    d["ring"]["optics"]["q_loaded"]["value"] = 5000
    with pytest.raises(ConfigError, match="outside its own range"):
        io_load_device(d)
    d = _mini_dict()
    d["ring"]["monitor"]["responsivity_a_per_w"] = _leaf(3.0)
    with pytest.raises(ConfigError, match="physical bounds"):
        io_load_device(d)


def test_derived_only_key_rejected():
    d = _mini_dict()
    d["ring"]["optics"]["dn_eff_dt_per_k"] = _leaf(2e-4)
    with pytest.raises(ConfigError, match="R1_thermo_optic"):
        io_load_device(d)


def test_ring_list_length_checked():
    d = _mini_dict()
    d["ring"]["optics"]["resonance_offset_nm"]["value"] = [7.6, 7.7, 7.8]
    with pytest.raises(ConfigError, match="expected 4"):
        io_load_device(d)


def test_sources_checked_when_known():
    d = _mini_dict()
    d["meta"]["kind"] = "preset"
    srcs = d["meta"].pop("sources")
    with pytest.raises(ConfigError, match="LM26-P"):
        io_load_device(d, sources={"OTHER"})
    io_load_device(d, sources=set(srcs))


# ---------------------------------------------------------------------------------------------------------- timing rule

def test_latency_must_be_whole_ticks():
    d = _mini_dict()
    d["ring"]["monitor"]["adc_latency_s"]["value"] = 1.5e-6
    with pytest.raises(ConfigError, match="ring.monitor.adc_latency_s.*whole number of ticks"):
        io_load_device(d)
    d = _mini_dict()
    d["ring"]["monitor"]["adc_rate_hz"]["value"] = 300e3          # 3.33 us period
    with pytest.raises(ConfigError, match="adc_rate_hz"):
        io_load_device(d)
    d = _mini_dict()
    d["controller_interface"]["update_rate_hz"] = 30e3
    with pytest.raises(ConfigError, match="update_rate_hz"):
        io_load_device(d)


# -------------------------------------------------------------------------------------------------------------- extends

def test_extends_child_must_restate_provenance(tmp_path):
    _write_yaml(tmp_path, "base.yaml", _mini_dict())
    child = {"extends": "base", "meta": {"name": "child", "kind": "test", "sources": {"TEST": "x"}},
             "ring": {"heater": {"p_fsr_mw": {"value": 30.0}}}}
    with pytest.raises(ConfigError, match="without restating provenance and generation"):
        io_load_device(_write_yaml(tmp_path, "child.yaml", child))
    child["ring"]["heater"]["p_fsr_mw"] = {"value": 30.0, "provenance": "assumed", "generation": "none"}
    cfg = io_load_device(_write_yaml(tmp_path, "child.yaml", child))
    lf = cfg.leaves["ring.heater.p_fsr_mw"]
    assert lf.value == 30.0 and lf.provenance == "assumed" and lf.source == "LM-T"   # source inherited
    assert any("value changed" in o for o in lf.origin) and len(cfg.files) == 2


def test_extends_note_only_change_is_free(tmp_path):
    _write_yaml(tmp_path, "base.yaml", _mini_dict())
    child = {"extends": "base", "meta": {"name": "c2", "kind": "test"},
             "ring": {"heater": {"p_fsr_mw": {"note": "new note"}}}}
    # a mapping without value/from is a section, not a leaf: p_fsr_mw.note is then an unknown key
    with pytest.raises(ConfigError):
        io_load_device(_write_yaml(tmp_path, "c2.yaml", child))


def test_extends_yaml_path_is_tried_beside_the_extending_file_first(tmp_path, monkeypatch):
    """``extends: parent.yaml`` loads the parent beside the extending file, not a same-named file in the working
    directory (a bare preset name already worked this way)."""
    beside = _mini_dict()
    beside["ring"]["heater"]["p_fsr_mw"]["value"] = 31.0
    lib = tmp_path / "lib"
    lib.mkdir()
    _write_yaml(lib, "parent.yaml", beside)
    child = _write_yaml(lib, "child.yaml", {"extends": "parent.yaml", "meta": {"name": "child", "kind": "test"}})
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    _write_yaml(cwd, "parent.yaml", _mini_dict())                              # p_fsr_mw 25.45, the wrong file
    monkeypatch.chdir(cwd)
    cfg = io_load_device(child)
    assert cfg.leaves["ring.heater.p_fsr_mw"].value == 31.0
    assert str((lib / "parent.yaml").resolve()) in cfg.files


def test_mapping_with_null_meta_loads(tmp_path):
    """A mapping with ``meta: null`` loads (it raised AttributeError); its name is '<mapping>'."""
    d = _mini_dict()
    srcs = set(d["meta"]["sources"])
    d["meta"] = None
    cfg = io_load_device(d, sources=srcs)
    assert cfg.name == "<mapping>" and cfg.helper_ring_count == 4


def test_extends_cycle(tmp_path):
    _write_yaml(tmp_path, "a.yaml", {"extends": "b", "meta": {"name": "a"}})
    _write_yaml(tmp_path, "b.yaml", {"extends": "a", "meta": {"name": "b"}})
    with pytest.raises(ConfigError, match="cycle"):
        io_load_device(tmp_path / "a.yaml")


def test_corner_preset_only_selects(tmp_path):
    _write_yaml(tmp_path, "base.yaml", _mini_dict())
    corner = {"extends": "base", "meta": {"name": "h86", "kind": "corner"},
              "alts": {"uncertainty.thermo_optic": "H86"}}
    cfg = io_load_device(_write_yaml(tmp_path, "h86.yaml", corner))
    assert cfg.leaves["ring.thermal.dlambda_dt_pm_per_k"].value == 86.0
    assert cfg.leaves["ring.thermal.dlambda_dt_pm_per_k"].provenance == "printed"
    assert cfg.leaves["ring.thermal.dlambda_dt_beta_per_k"].value == 0.0
    assert cfg.uncertainty["thermo_optic"].pinned == "H86"
    corner["ring"] = {"optics": {"q_loaded": {"value": 4000, "provenance": "assumed", "generation": "none"}}}
    with pytest.raises(ConfigError, match="corner preset may contain only"):
        io_load_device(_write_yaml(tmp_path, "bad.yaml", corner))


# --------------------------------------------------------------------------------------------------- alts and overrides

def test_leaf_alternative_selection_pins_hypothesis():
    cfg = io_load_device(MINI, alts={"ring.optics.fsr_thz": "window_a"})
    lf = cfg.leaves["ring.optics.fsr_thz"]
    assert lf.value == 1.40 and lf.selected_alt == "window_a" and lf.provenance == "inferred"
    assert cfg.uncertainty["fsr"].pinned == "window_a"
    # selecting a dlambda/dT alternative restricts or pins the thermo_optic hypothesis consistently
    cfg = io_load_device(MINI, alts=["ring.thermal.dlambda_dt_pm_per_k=bench"])
    assert cfg.uncertainty["thermo_optic"].pinned == "bench"


def test_unknown_alternative():
    with pytest.raises(ConfigError, match="no alternative 'H99'"):
        io_load_device(MINI, alts={"ring.thermal.dlambda_dt_pm_per_k": "H99"})
    with pytest.raises(ConfigError, match="no choice"):
        io_load_device(MINI, alts={"uncertainty.thermo_optic": "H99"})


def test_interval_corner_pin():
    cfg = io_load_device(MINI, alts={"uncertainty.q_loaded": "low_q"})
    assert cfg.uncertainty["q_loaded"].pinned == 2600


def test_older_preset_can_record_the_retired_optical_order_count():
    source = _mini_dict()
    source.setdefault("ring", {}).setdefault("optics", {})["tcmt_orders"] = 5
    with pytest.warns(UserWarning, match="retired setting"):
        cfg = io_load_device(source)
    assert cfg.helper_device_value("fidelity.optics_model") == "exact"
    assert "ring.optics.tcmt_orders" not in cfg.leaves
    with pytest.raises(ConfigError, match="tcmt_orders"):
        io_load_device(_mini_dict(), overrides=["ring.optics.tcmt_orders=5"])


def test_replacing_an_open_group_discards_earlier_children_but_keeps_later_ones():
    cfg = io_load_device(MINI, overrides=[
        "scenario.params.extra=1", "scenario.params={rings: [0], residual_swing: 0.25}",
        "scenario.params.rings=[1]",
    ])
    assert cfg.helper_device_value("scenario.params") == {"rings": [1], "residual_swing": .25}
    assert not cfg.validation_contains_input("scenario.params.extra")
    with pytest.raises(ConfigError, match="parent must be a mapping"):
        io_load_device(MINI, overrides=["scenario.params=7", "scenario.params.rings=[0]"])


def test_overrides_dict_and_strings():
    cfg = io_load_device(MINI, overrides={"ring.optics.q_loaded": 4100, "sim.dt_plant_s": 1e-6})
    lf = cfg.leaves["ring.optics.q_loaded"]
    assert lf.value == 4100 and lf.provenance == "override" and lf.base_provenance == "read-off"
    assert cfg.uncertainty["q_loaded"].pinned == "override"
    cfg = io_load_device(MINI, overrides=["ring.optics.q_loaded=4100", "uncertainty.q_loaded.high=4150",
                                "variation.ring.heater.r_cold_ohm.ring_sigma=1.0", "controller.params.kp=0.3"])
    assert cfg.uncertainty["q_loaded"].fields["high"] == 4150
    with pytest.raises(ConfigError, match="outside the range"):     # a world's value must lie in the leaf's range
        io_load_device(MINI, overrides=["uncertainty.q_loaded.high=4500"])
    assert cfg.variation["ring.heater.r_cold_ohm"].fields["ring_sigma"] == 1.0
    assert cfg.helper_device_value("controller.params.kp") == 0.3
    with pytest.raises(ConfigError, match="must be 'path=value'"):
        io_load_device(MINI, overrides=["ring.optics.q_loaded"])


# --------------------------------------------------------------------------------------- uncertainty / variation format

def test_uncertainty_entry_validation():
    d = _mini_dict()
    d["uncertainty"]["thermo_optic"]["nominal"] = "H99"
    with pytest.raises(ConfigError, match="nominal 'H99'"):
        io_load_device(d)
    d = _mini_dict()
    d["uncertainty"]["thermo_optic"]["choices"]["H86"]["ring.thermal.dlambda_dt_pm_per_k"] = "H87"
    with pytest.raises(ConfigError, match="no alternative 'H87'"):
        io_load_device(d)
    d = _mini_dict()
    d["uncertainty"]["q_loaded"]["low"] = 5000
    with pytest.raises(ConfigError, match="low <= high"):
        io_load_device(d)
    d = _mini_dict()
    d["uncertainty"]["bad"] = {"kind": "interval", "target": "ring.heater.efficiency_nm_per_mw", "low": 0.3,
                               "high": 0.5, "provenance": "assumed", "generation": "none", "source": "TEST"}
    with pytest.raises(ConfigError, match="derived"):
        io_load_device(d)
    d = _mini_dict()
    d["uncertainty"]["thermal"]["time_scale_fast"]["kind"] = "range"
    with pytest.raises(ConfigError, match="kind 'range'"):
        io_load_device(d)


def test_variation_entry_validation():
    d = _mini_dict()
    d["variation"]["ring.heater.r_cold_ohms"] = {"ring_sigma": 1.0, "provenance": "assumed", "generation": "none",
                                                 "source": "TEST"}
    with pytest.raises(ConfigError, match="did you mean ring.heater.r_cold_ohm"):
        io_load_device(d)
    d = _mini_dict()
    d["variation"]["ring.geometry.radius_um"] = {"ring_sigma": 0.01, "provenance": "assumed", "generation": "none",
                                                 "source": "TEST"}
    with pytest.raises(ConfigError, match="free relation member"):
        io_load_device(d)
    d = _mini_dict()
    d["variation"]["ring.heater.r_cold_ohm"]["line_sigma"] = 1.0
    with pytest.raises(ConfigError, match="line_sigma needs level line"):
        io_load_device(d)


# ------------------------------------------------------------------------------------------------------------ artefacts

def _artefact(root: Path, name="modes_test.json", data=None, good_sha=True, inputs=None):
    ext = root / "extracted"
    ext.mkdir(parents=True, exist_ok=True)
    p = ext / name
    data = data or {"n_g": 4.05, "dlambda_dt_pm_per_k": {"t_c": [25.0, 105.0], "value": [67.0, 75.0]},
                    "jacobian": {"d": ["width_nm"], "of": {"lambda_res_nm_per_nm": [1.1]}}}
    p.write_text(json.dumps(data))
    sha = hashlib.sha256(p.read_bytes()).hexdigest() if good_sha else "0" * 64
    side = {"schema": "modes/1", "sha256": sha}
    if inputs:
        side["inputs"] = inputs
    (ext / (name + ".sidecar.json")).write_text(json.dumps(side))
    return p


def test_from_artefact(tmp_path):
    _artefact(tmp_path, inputs={"geometry": {"provenance": "assumed", "width_nm": 400}})
    d = _mini_dict()
    d["ring"]["optics"]["n_g"] = {"from": "extracted/modes_test.json:n_g", "generation": "none", "source": "R06"}
    d["ring"]["thermal"]["dlambda_dt_pm_per_k"] = {
        "value": {"from": "extracted/modes_test.json:dlambda_dt_pm_per_k", "at": {"t_c": 65.0}},
        "provenance": "solver", "generation": "none", "source": "R06"}
    del d["uncertainty"]["thermo_optic"]            # it selects alternatives that this leaf no longer has
    cfg = io_load_device(d, data_root=tmp_path)
    ng = cfg.leaves["ring.optics.n_g"]
    assert ng.value == 4.05 and ng.provenance == "solver(assumed-geometry)"
    assert helper_evidence_rank(ng.provenance) == helper_evidence_rank("assumed")
    assert ng.artefact["sha256"] and ng.artefact["key"] == "n_g"
    assert cfg.leaves["ring.thermal.dlambda_dt_pm_per_k"].value == pytest.approx(71.0)


def test_from_artefact_sha_mismatch_and_missing(tmp_path):
    _artefact(tmp_path, good_sha=False)
    d = _mini_dict()
    d["ring"]["optics"]["n_g"] = {"from": "extracted/modes_test.json:n_g", "generation": "none", "source": "R06"}
    with pytest.raises(ArtefactError, match="sha256"):
        io_load_device(d, data_root=tmp_path)
    d["ring"]["optics"]["n_g"]["from"] = "extracted/nothing.json:n_g"
    with pytest.raises(ArtefactError, match="not found"):
        io_load_device(d, data_root=tmp_path)
    _artefact(tmp_path)
    d["ring"]["optics"]["n_g"]["from"] = "extracted/modes_test.json:n_gg"
    with pytest.raises(ArtefactError, match="n_gg"):
        io_load_device(d, data_root=tmp_path)
    d["ring"]["optics"]["n_g"] = {"from": "extracted/modes_test.json:n_g", "provenance": "printed",
                                  "generation": "none", "source": "R06"}
    with pytest.raises(ConfigError, match="provenance 'solver'"):
        io_load_device(d, data_root=tmp_path)


@pytest.mark.parametrize("broken", ["checksum", "key", "bad JSON", "list", "input list", "bad table"])
def test_present_solver_table_cannot_fall_back_on_invalid_evidence(tmp_path, broken):
    """A misleading filename or diagnostic must never substitute an assumed number for a corrupt solver output."""
    name = "not found under this name.json"
    table = _artefact(tmp_path, name=name, good_sha=broken != "checksum")
    metadata = table.with_name(name + ".sidecar.json")
    info = json.loads(metadata.read_text())
    if broken == "bad JSON":
        metadata.write_text("{")
    elif broken == "list":
        metadata.write_text("[]")
    elif broken == "input list":
        metadata.write_text(json.dumps(dict(info, inputs=["unknown"])))
    elif broken == "bad table":
        table.write_text("{")
        metadata.write_text(json.dumps(dict(info, sha256=hashlib.sha256(table.read_bytes()).hexdigest())))
    key = "absent" if broken == "key" else "n_g"
    device = _mini_dict()
    device["ring"]["optics"]["n_g"] = {"from": f"extracted/{name}:{key}", "source": "R06", "generation": "none",
                                          "alternatives": {"fallback": _leaf(4.0)}}
    with pytest.raises(ArtefactError, match=name):
        io_load_device(device, data_root=tmp_path)


def test_inline_hypothesis_records_its_actual_source(tmp_path):
    """The resolved experiment must identify the selected input even when the original value came from a solver."""
    _artefact(tmp_path)
    device = _mini_dict()
    device["ring"]["optics"]["n_g"] = dict(device["ring"]["optics"]["n_g"], **{"from": "extracted/modes_test.json:n_g",
                                                  "provenance": "solver", "generation": "none", "source": "R06"})
    device["uncertainty"]["group_index"] = {
        "kind": "hypothesis", "choices": {"nominal": {}, "measured": {"ring.optics.n_g": {"value": 4.08}}},
        "nominal": "nominal", "provenance": "read-off", "generation": "LIGHTMATTER_2025", "source": "TEST"}
    cfg = io_load_device(device, data_root=tmp_path, alts={"uncertainty.group_index": "measured"})
    selected = cfg.packing_device_tree()["ring"]["optics"]["n_g"]
    assert (selected["value"], selected["provenance"], selected["generation"], selected["source"]) == (
        4.08, "read-off", "LIGHTMATTER_2025", "TEST")
    assert "selected_alt" not in selected and "artefact" not in selected


def test_custom_experiment_can_draw_or_pin_a_bare_hypothesis_value():
    """A hand-written experiment can use a literal. Pinning it must match the same value in a sampled world."""
    from mrm.params import assembly_device_worlds

    device = _mini_dict()
    device["meta"]["kind"] = "experiment"
    device["uncertainty"]["group_index"] = {
        "kind": "hypothesis", "choices": {"base": {}, "estimated": {"ring.optics.n_g": 4.08}},
        "nominal": "base", "provenance": "inferred", "source": "TEST", "generation": "none"}
    sampled = assembly_device_worlds(io_load_device(device), 20, 10, variation="off", thermal_hook=None)
    selected = sampled.world["group_index"] == sampled.world_choices["group_index"].index("estimated")
    assert selected.any()
    pinned = io_load_device(device, alts={"uncertainty.group_index": "estimated"})
    assert pinned.helper_device_value("ring.optics.n_g") == 4.08
    np.testing.assert_array_equal(sampled.optics.n_g[selected], 4.08)


def test_reselecting_a_named_alternative_preserves_its_original_source():
    """A previous choice's stronger evidence cannot follow the next value into the experiment record."""
    device = _mini_dict()
    device["ring"]["optics"]["n_g"]["alternatives"] = {
        "optical_measurement": _leaf(4.06, "printed", "LIGHTMATTER_2026", "TEST"),
        "estimate": {"value": 4.04}}
    device["alts"] = {"ring.optics.n_g": "optical_measurement"}
    cfg = io_load_device(device, alts={"ring.optics.n_g": "estimate"})
    leaf = cfg.leaves["ring.optics.n_g"]
    assert (leaf.value, leaf.provenance, leaf.generation, leaf.source) == (4.04, "inferred", "none", "R01")


def test_missing_explicit_file_cannot_select_a_different_shipped_device(tmp_path):
    with pytest.raises(ConfigError, match="lightmatter_2026_eight_ring_transmitter.yaml.*not found"):
        io_load_device(tmp_path / "lightmatter_2026_eight_ring_transmitter.yaml")


@pytest.mark.parametrize("contents", ["false", "0", "[]"])
def test_non_mapping_device_document_names_the_invalid_file(tmp_path, contents):
    path = tmp_path / "device.yaml"
    path.write_text(contents)
    with pytest.raises(ConfigError, match="device.yaml: top level must be a mapping"):
        io_load_device(path)


def test_per_ring_integer_field_must_cover_the_whole_device():
    device = _mini_dict()
    device["ring"]["optics"]["order"] = _leaf([110, 111])
    with pytest.raises(ConfigError, match="ring-level list has 2 values, expected 4"):
        io_load_device(device)


def test_restored_file_timestamp_cannot_hide_modified_solver_values(tmp_path):
    import os
    from mrm.params.config import io_read_solver_value

    path = _artefact(tmp_path)
    ref = "extracted/modes_test.json:n_g"
    assert io_read_solver_value(ref, None, tmp_path)[0] == 4.05
    stamp = path.stat()
    path.write_text(path.read_text().replace("4.05", "5.05"))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(ArtefactError, match="sha256"):
        io_read_solver_value(ref, None, tmp_path)


@pytest.mark.parametrize("axis,values,expected", [
    ([105, 25], [75, 67], 71.0),
    ([25, 105], [67, 75], 71.0),
    ([25, 105, 65], [67, 75, 71], None),
    ([25, 25, 105], [67, 68, 75], None),
    ([25, 105], [67], None),
    ([25, 105], [67, float("nan")], None),
])
def test_physical_interpolation_pairs_each_sample_with_its_coordinate(tmp_path, axis, values, expected):
    from mrm.params.config import io_read_solver_value

    _artefact(tmp_path, data={"slope": {"t_c": axis, "value": values}})
    args = ("extracted/modes_test.json:slope", {"t_c": 65}, tmp_path)
    if expected is None:
        with pytest.raises(ArtefactError):
            io_read_solver_value(*args)
    else:
        assert io_read_solver_value(*args)[0] == expected


def test_from_artefact_in_alternative(tmp_path):
    _artefact(tmp_path)
    d = _mini_dict()
    d["ring"]["optics"]["n_g"]["alternatives"] = {
        "t200": {"from": "extracted/modes_test.json:n_g", "provenance": "solver"}}
    cfg = io_load_device(d, data_root=tmp_path, alts={"ring.optics.n_g": "t200"})
    assert cfg.leaves["ring.optics.n_g"].value == 4.05
    assert cfg.leaves["ring.optics.n_g"].artefact["file"] == "extracted/modes_test.json"


# ----------------------------------------------------------------------------------------------------- review additions

def test_fidelity_rules_hold_in_every_hypothesis_world():
    """A per-world switch reached by a hypothesis must find its required keys (it gave nan full scales before)."""
    d = _mini_dict()
    d["uncertainty"]["heater_driver"]["choices"]["power"] = {"ring.heater.driver_mode": "power"}
    with pytest.raises(ConfigError, match=r"heater_driver=power.*full_scale_w"):
        io_load_device(d)
    d["ring"]["heater"]["full_scale_w"] = _leaf(0.05)
    io_load_device(d)


def test_multiplicative_draws_of_affine_or_log_keys_rejected():
    d = _mini_dict()
    d["uncertainty"]["tref"] = {"kind": "interval", "target": "ring.optics.resonance_offset_ref_temp_c",
                                "mode": "scale", "low": 0.9, "high": 1.1, "provenance": "assumed",
                                "generation": "none", "source": "TEST"}
    with pytest.raises(ConfigError, match="affine"):
        io_load_device(d)
    d = _mini_dict()
    d["variation"]["laser.power_per_line_dbm"] = {"level": "line", "rel_sigma": 0.05, "provenance": "assumed",
                                                  "generation": "none", "source": "TEST"}
    with pytest.raises(ConfigError, match="logarithmic"):
        io_load_device(d)
    d["variation"]["laser.power_per_line_dbm"] = {"level": "line", "line_sigma": 0.5, "provenance": "assumed",
                                                  "generation": "none", "source": "TEST"}
    io_load_device(d)                                                         # an additive spread in dB is fine


def test_interval_and_dist_entry_checks():
    def entry(**kw):
        d = _mini_dict()
        d["uncertainty"]["x"] = dict(kw, provenance="assumed", generation="none", source="TEST")
        return d
    with pytest.raises(ConfigError, match="triangular"):
        io_load_device(entry(kind="interval", target="ring.optics.q_loaded", low=3500, high=4200, dist="triangular",
                   nominal=5000))
    with pytest.raises(ConfigError, match="physical bounds"):
        io_load_device(entry(kind="interval", target="ring.optics.q_loaded", low=10, high=4200))
    with pytest.raises(ConfigError, match="truncate"):
        io_load_device(entry(kind="dist", target="ring.monitor.dark_i0_na", mean=5.0, sigma=1.0, truncate=[30.0, 1.0]))
    with pytest.raises(ConfigError, match="lognormal needs mean > 0"):
        io_load_device(entry(kind="dist", target="ring.monitor.dark_i0_na", dist="lognormal", mean=0.0, sigma=1.0))


@pytest.mark.parametrize(("fields", "problem"), [
    ({"kind": "interval", "low": [3500], "high": 4000}, "low <= high"),
    ({"kind": "dist", "mean": 3800, "sigma": [25]}, "sigma"),
    ({"kind": "dist", "mean": 3800, "sigma": 0, "truncate": [3600, 3700]}, "only possible value"),
    ({"kind": "interval", "low": 3500, "high": 4000, "corners": ["fast"]}, "corners"),
    ({"kind": "interval", "low": 3500, "high": 4000, "corners": {"fast": {}}}, "corners.fast"),
    ({"kind": "interval", "low": 3500, "high": 4000, "nominal": float("nan")}, "nominal"),
])
def test_invalid_uncertainty_is_reported_before_worlds_are_drawn(fields, problem):
    device = _mini_dict()
    device["uncertainty"]["q_loaded"] = dict(fields, target="ring.optics.q_loaded",
                                               provenance="assumed", source="TEST", generation="none")
    with pytest.raises(ConfigError, match=problem):
        io_load_device(device)


def test_random_hypothesis_needs_finite_weights():
    device = _mini_dict()
    device["uncertainty"]["thermo_optic"]["weights"] = {"H86": float("nan")}
    with pytest.raises(ConfigError, match="weights"):
        io_load_device(device)


def test_alternative_values_and_ranges_are_checked():
    d = _mini_dict()
    d["ring"]["optics"]["q_loaded"]["alternatives"]["bad"] = {"value": "high", "provenance": "assumed"}
    with pytest.raises(ConfigError, match="alternatives.bad"):
        io_load_device(d)
    d = _mini_dict()
    d["ring"]["thermal"]["dlambda_dt_pm_per_k"]["alternatives"]["H86"]["value"] = 0.086    # nm/K typed as pm/K
    with pytest.raises(ConfigError, match="physical bounds"):
        io_load_device(d)
    d = _mini_dict()
    d["ring"]["optics"]["q_loaded"]["range"] = [3000]
    with pytest.raises(ConfigError, match="range must be"):
        io_load_device(d)


def test_hash_covers_alternatives_and_is_stable():
    """Two configs that realize differently must not share Config.helper_device_fingerprint(); drawing an alternative must not change
    it."""
    from mrm.params.realize import assembly_device_worlds
    a = io_load_device(MINI)
    d = _mini_dict()
    d["ring"]["thermal"]["dlambda_dt_pm_per_k"]["alternatives"]["H86"]["value"] = 80.0
    assert io_load_device(d).helper_device_fingerprint() != a.helper_device_fingerprint()
    h0 = a.helper_device_fingerprint()
    assembly_device_worlds(a, 8, 0, thermal_hook=None)
    assert a.helper_device_fingerprint() == h0 == io_load_device(MINI).helper_device_fingerprint()


def test_fingerprint_records_a_partially_restricted_world_distribution():
    """Two permitted choices have different probabilities from all three, even without a fixed value."""
    device = io_load_device(MINI)
    unrestricted = device.helper_device_fingerprint()
    entry = device.uncertainty["thermo_optic"]
    entry.restrict = ["H_solver", "H86"]
    assert entry.pinned is None
    assert device.packing_device_tree()["uncertainty"]["thermo_optic"]["restrict"] == entry.restrict
    assert device.helper_device_fingerprint() != unrestricted


def test_hash_stable_after_drawing_an_artefact_alternative(tmp_path):
    from mrm.params.realize import assembly_device_worlds
    _artefact(tmp_path)
    d = _mini_dict()
    d["ring"]["optics"]["n_g"]["alternatives"] = {"t200": {"from": "extracted/modes_test.json:n_g",
                                                           "provenance": "solver"}}
    d["uncertainty"]["xsec"] = {"kind": "hypothesis", "target": "ring.optics.n_g", "choices": ["default", "t200"],
                                "nominal": "default", "provenance": "assumed", "generation": "none", "source": "TEST"}
    cfg = io_load_device(d, data_root=tmp_path)
    h0 = cfg.helper_device_fingerprint()
    p = assembly_device_worlds(cfg, 16, 0, variation="off", thermal_hook=None)
    assert set(np.unique(p.optics.n_g)) == {4.0, 4.05}
    assert cfg.helper_device_fingerprint() == h0


def test_override_of_a_per_world_switch_holds_in_every_world():
    """--set ring.heater.driver_mode=current used to be overwritten by the hypothesis draw in every world."""
    from mrm.params.realize import assembly_device_worlds
    cfg = io_load_device(MINI, overrides=["ring.heater.driver_mode=current"])
    assert cfg.uncertainty["heater_driver"].pinned == "current"
    for mode in ("nominal", "sample"):
        p = assembly_device_worlds(cfg, 16, 0, uncertainty=mode, thermal_hook=None)
        assert np.all(p.heater.driver_mode == 1), mode
    # a value no choice gives: the hypothesis is pinned to its nominal and the switch keeps the override
    with pytest.warns(UserWarning, match="not a choice"):
        cfg = io_load_device(MINI, overrides={"ring.heater.driver_mode": "power", "ring.heater.full_scale_w": 0.05})
    p = assembly_device_worlds(cfg, 8, 0, thermal_hook=None)
    assert np.all(p.heater.driver_mode == 2) and np.all(p.heater.full_scale_w == 0.05)


def test_hypothesis_nominal_must_be_the_config_as_written():
    """derive(), the table and explain show the leaves; the nominal world must therefore select exactly them."""
    d = _mini_dict()
    d["uncertainty"]["thermo_optic"]["nominal"] = "H86"
    with pytest.raises(ConfigError, match="nominal choice 'H86'"):
        io_load_device(d)
    d = _mini_dict()
    d["uncertainty"]["heater_driver"]["nominal"] = "current"
    with pytest.raises(ConfigError, match="nominal choice 'current'"):
        io_load_device(d)
    io_load_device(MINI, alts={"uncertainty.thermo_optic": "H86"})        # a pinned entry applies its choice: consistent


def test_derived_tag_only_on_relation_members():
    d = _mini_dict()
    d["ring"]["monitor"]["gain_scale"] = {"value": None, "provenance": "derived"}
    with pytest.raises(ConfigError, match="no relation computes it"):
        io_load_device(d)


@pytest.mark.parametrize("reverse", [False, True])
def test_worlds_respect_every_selected_thermal_property(reverse):
    """Selecting a slope and its temperature dependence must constrain the same simulated device."""
    from mrm.params import assembly_device_worlds

    device = _mini_dict()
    slope = "ring.thermal.dlambda_dt_pm_per_k"
    curvature = "ring.thermal.dlambda_dt_beta_per_k"
    hypothesis = device["uncertainty"]["thermo_optic"]
    hypothesis["choices"]["bench_flat"] = {slope: "bench", curvature: "const"}
    pins = [(slope, "bench"), (curvature, "const")]
    cfg = io_load_device(device, alts=dict(reversed(pins) if reverse else pins))
    worlds = assembly_device_worlds(cfg, 24, 13, variation="off", thermal_hook=None)
    names = worlds.world_choices["thermo_optic"]
    assert {names[i] for i in worlds.world["thermo_optic"]} == {"bench_flat"}
    np.testing.assert_allclose(worlds.values[slope], 62.5e-12, rtol=1e-14, atol=0)
    np.testing.assert_array_equal(worlds.values[curvature], 0.0)


@pytest.mark.parametrize("reverse", [False, True])
def test_incompatible_world_choices_report_the_conflict(reverse):
    slope = "ring.thermal.dlambda_dt_pm_per_k"
    pins = [(slope, "bench"), ("uncertainty.thermo_optic", "H86")]
    with pytest.raises(ConfigError, match="uncertainty.thermo_optic"):
        io_load_device(MINI, alts=dict(reversed(pins) if reverse else pins))


@pytest.mark.parametrize("from_file", [False, True])
@pytest.mark.parametrize(("entry", "expected"), [
    ({"meta": ["wrong"]}, "meta must be a mapping"),
    ({"meta": {"kind": "experimnt"}}, "meta.kind"),
    ({"meta": {"sources": ["TEST"]}}, "meta.sources"),
    ({"variation": ["ring"]}, "variation must be a mapping"),
    ({"uncertainty": ["ring"]}, "uncertainty must be a mapping"),
])
def test_malformed_custom_setup_has_the_same_diagnostic_in_yaml_and_python(tmp_path, entry, expected, from_file):
    device = dict(_mini_dict(), **entry)
    if from_file:
        device = _write_yaml(tmp_path, "broken.yaml", device)
    with pytest.raises(ConfigError, match=expected):
        io_load_device(device)
