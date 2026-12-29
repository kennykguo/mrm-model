"""Checks the strict schema mrm.params.schema: the key list format, did-you-mean suggestions, deleted keys and the
fidelity rules (a switch that requires or forbids other keys).

A typo in an override or a preset must be an error that names the right key: before the strict schema, an override
typo such as ``r_cold_ohms`` silently ran the nominal model.
"""
import copy
from pathlib import Path

import pytest

from mrm.params import schema
from mrm.params.config import ConfigError, io_load_device, io_read_yaml

MINI = Path(__file__).resolve().parents[1] / "data" / "mini.yaml"   # the small 4-ring test config


def _mini_dict():
    """A fresh copy of tests/data/mini.yaml as a dict (safe to modify)."""
    return copy.deepcopy(io_read_yaml(MINI.read_text()))


def test_archived_tcmt_is_rejected_in_config():
    with pytest.raises(ConfigError, match="fidelity.optics_model"):
        io_load_device(_mini_dict(), overrides=["fidelity.optics_model=tcmt"])


def test_key_format():
    types = {"float", "int", "bool", "str", "enum", "list_float", "list_int", "list_str", "table", "map"}
    for k in schema.SCHEMA.values():
        assert k.type in types, k.path
        assert k.level in ("die", "ring", "line", "global"), k.path
        if k.physical:
            assert k.default is None, f"{k.path}: a physical number never has a schema default"
        if k.type == "enum":
            assert k.enum, k.path
            if k.default is not None:
                assert k.default in k.enum, k.path
        if k.per_world:
            assert k.type == "enum" and not k.physical, k.path
        for path, _ in k.required_if + k.forbidden_if:
            assert path in schema.SCHEMA, f"{k.path}: condition on unknown key {path}"
        assert k.path.split(".")[0] in schema.TOP_SECTIONS, k.path


def test_extend_rejects_duplicates():
    with pytest.raises(ValueError, match="twice"):
        schema.assembly_register_keys([schema.Key("sim.dt_plant_s")])


def test_did_you_mean():
    assert "ring.heater.r_cold_ohm" in schema.helper_suggest_fields("ring.heater.r_cold_ohms")
    assert "ring.optics.q_loaded" in schema.helper_suggest_fields("ring.optics.q_load")


def test_typo_override_is_an_error_with_suggestion():
    # the failure the strict schema prevents: "an override typo (r_cold_ohms) silently runs the nominal model"
    with pytest.raises(ConfigError, match="r_cold_ohm"):
        io_load_device(_mini_dict(), overrides=["ring.heater.r_cold_ohms=50"])


def test_typo_in_preset_is_an_error():
    d = _mini_dict()
    d["ring"]["optics"]["q_loadd"] = {"value": 3800, "provenance": "printed", "generation": "LIGHTMATTER_2025", "source": "LM-T"}
    with pytest.raises(ConfigError, match="did you mean ring.optics.q_loaded"):
        io_load_device(d)


def test_deleted_key_message():
    d = _mini_dict()
    d["ring"]["optics"]["absorbed_fraction"] = {"value": 0.3, "provenance": "assumed", "generation": "none",
                                                "source": "TEST"}
    with pytest.raises(ConfigError, match="loss_budget"):
        io_load_device(d)


@pytest.mark.parametrize(("key", "value"), [
    ("thermal_model", "rom"), ("thermo_optic_order", 1), ("heater_anchor", "lock_slope"),
    ("self_heating", "off"), ("shot_noise", "off"), ("backscatter", "off"), ("data_modulation", "lut"),
])
def test_experiments_cannot_select_an_alternative_calculation(key, value):
    with pytest.raises(ConfigError, match=f"fidelity.{key}"):
        io_load_device(_mini_dict(), overrides={f"fidelity.{key}": value})


def test_driver_mode_requires_its_full_scale():
    d = _mini_dict()
    d["ring"]["heater"]["driver_mode"] = "power"
    with pytest.raises(ConfigError, match="full_scale_w"):
        io_load_device(d)


def test_junction_model_accepts_only_the_analytic_law():
    d = _mini_dict()
    d["fidelity"]["junction_model"] = "external"
    with pytest.raises(ConfigError, match="fidelity.junction_model"):
        io_load_device(d)


def test_junction_requires_analytic_tuning_efficiency():
    d = _mini_dict()
    del d["ring"]["junction"]["eff_at_0v_pm_per_v"]
    with pytest.raises(ConfigError, match="eff_at_0v_pm_per_v"):
        io_load_device(d)


def test_enum_value_checked():
    d = _mini_dict()
    d["fidelity"]["thermal_model"] = "romm"
    with pytest.raises(ConfigError, match="fidelity.thermal_model"):
        io_load_device(d)


def test_bias_binding_forbids_scenario_bias():
    d = _mini_dict()
    d["controller_interface"]["bind"] = {"tx.bias": "controller"}
    d["scenario"] = {"bias_v": 2.0}
    with pytest.raises(ConfigError, match="scenario.bias_v"):
        io_load_device(d)


def test_enum_code():
    assert schema.helper_enum_code("ring.heater.driver_mode", "current") == 1
    assert schema.helper_relation_members("R3_geometry")


def test_rejected_schema_extension_leaves_the_supported_keys_unchanged(monkeypatch):
    """A failed group registration must not introduce a key only some callers know about."""
    monkeypatch.setattr(schema, "SCHEMA", schema.SCHEMA.copy())
    new = schema.Key("test.extension")
    with pytest.raises(ValueError, match="registered twice"):
        schema.assembly_register_keys([new, schema.SCHEMA["sim.dt_plant_s"]])
    assert new.path not in schema.SCHEMA
