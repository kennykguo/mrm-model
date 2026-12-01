from linting.structure.check import RULES, check_source


def test_size_limit_includes_comments_so_a_reader_can_predict_module_length():
    limit = RULES["modules"]["max_lines"]
    assert not check_source("# a line\n" * limit)
    findings = check_source("# a line\n" * (limit + 1))
    assert [(item.line, item.rule) for item in findings] == [(limit + 1, "module-size")]


def test_second_function_names_are_reported_in_modules_and_classes():
    source = """def io_read():
    pass
read = io_read
again = read
class Sensor:
    def io_sample(self):
        pass
    sample = io_sample
"""
    assert [f.line for f in check_source(source) if f.rule == "function-alias"] == [3, 4, 8]


def test_imports_distinguish_function_aliases_from_module_names_and_constants():
    from linting.structure.check import ROOT

    source = """from .optical import coupling as coefficients
from .optical.coupling import physics_energy_decay_rates_from_ring as rates
from .optical.layout import TWO_PI as full_turn
other_rates = coefficients.physics_energy_decay_rates_from_ring
full_angle = coefficients.TWO_PI
from .optics import physics_energy_decay_rates_from_ring as again
"""
    findings = check_source(source, ROOT / "mrm/plant/optics.py")
    assert [f.line for f in findings if f.rule == "function-alias"] == [2, 4, 6]



def test_forwarders_have_one_name_but_adapters_can_supply_a_default_or_change_argument_order():
    source = """@compiled
def helper_read(words, index):
    return words[index]
@compiled
def old(words, key):
    return helper_read(words, key)
@compiled
def helper_first(words, key=0):
    return helper_read(words, key)
@compiled
def helper_swapped(key, words):
    return helper_read(words, key)
def helper_python(words, index):
    return helper_read(words, index)
"""
    assert [f.line for f in check_source(source) if f.rule == "function-alias"] == [5]


def test_method_aliases_must_forward_the_same_receiver_and_inputs():
    source = """class Device:
    def packing_tree(self, other):
        return {}
    def old(self, other):
        return self.packing_tree(other)
    def helper_peer(self, other):
        return other.packing_tree(self)
    def helper_own(self, other=None):
        return self.packing_tree(other)
    @classmethod
    def helper_new(cls, other):
        return cls.packing_tree(other)
"""
    assert [f.line for f in check_source(source) if f.rule == "function-alias"] == [4]


def test_exception_string_retains_its_python_protocol_name():
    source = """class MissingChannel(KeyError):
    def __str__(self):
        return "observation channel was not declared"
def __str__():
    return "ordinary function"
def __getattr__(name):
    raise AttributeError(name)
"""
    assert [f.line for f in check_source(source) if f.rule == "name"] == [4]
    assert any(f.line == 2 and f.rule == "purpose" for f in check_source(source))


def test_iteration_context_and_equality_protocols_keep_their_names_only_on_classes():
    source = """class Window:
    def __iter__(self):
        return iter(())
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return None
    def __eq__(self, other):
        return True
    def __hash__(self):
        return 0
def __iter__():
    return iter(())
def __enter__():
    return None
"""
    assert [f.line for f in check_source(source) if f.rule == "name"] == [12, 14]


def name_lines(source, path=None):
    return [f.line for f in check_source(source, path) if f.rule == "name"]


def test_controller_hooks_keep_their_names_on_published_controller_subclasses():
    source = """from mrm.control.api import BaseController
class Lock(BaseController):
    def reset(self, spec):
        pass
    def step(self, obs):
        return {}
    def telemetry(self):
        return {}
    def load_factory_cal(self, table):
        pass
    @classmethod
    def from_params(cls, params):
        return cls(params)
    def reset_state(self):
        pass
    def ring_values(self):
        return {}
    @staticmethod
    def from_params_copy(params):
        return params
class Tuned(Lock):
    def step(self, obs):
        return {}
    def from_params(self, params):
        return self
"""
    assert name_lines(source) == [14, 16, 19, 24]
    findings = check_source(source)
    assert any(f.line == 3 and f.rule == "purpose" for f in findings)
    assert any(f.line == 3 and f.rule == "signature" for f in findings)


def test_measurement_protocol_methods_only_keep_the_names_used_by_their_readers():
    from linting.structure.check import ROOT

    for module, cls, methods, ordinary in (
        ("oracle", "Oracle", ("reset", "step", "telemetry"), "from_params"),
        ("sensitivity", "SobolResult", ("to_dict",), "reset"),
    ):
        path = ROOT / "mrm/validation" / f"{module}.py"
        source = f"class {cls}:\n" + "".join(f"    def {method}(self): pass\n" for method in (*methods, ordinary))
        assert name_lines(source, path) == [2 + len(methods)]
        unrelated = ROOT / "mrm/sim/unrelated.py"
        assert name_lines(source, unrelated) == list(range(2, 3 + len(methods)))


def test_same_method_names_on_other_classes_still_need_a_category():
    source = """from typing import Protocol
from mrm.plant.thermal import Plant
class BaseController:
    def step(self, obs):
        return {}
class Lookalike:
    name = "lookalike"
    latency_ticks = 0
    def reset(self, spec):
        pass
    def step(self, obs):
        return {}
    def telemetry(self):
        return {}
class Typed(Protocol):
    def step(self, obs): ...
class Unknown(Missing, Plant, BaseController):
    def step(self, obs):
        return {}
class Loop(Cycle):
    def reset(self, spec):
        pass
class Cycle(Loop):
    def reset(self, spec):
        pass
def step(obs):
    return {}
"""
    assert name_lines(source) == [4, 9, 11, 13, 16, 18, 21, 24, 26]


def test_controller_roots_resolve_through_aliases_package_wrappers_and_relative_imports():
    from linting.structure.check import ROOT

    source = """from mrm.control.api import BaseController as Base
from mrm.control import api
import mrm.control.interface.compiled as compiled_module
from .compiled import CompiledController
from .composite import CompositeController as Composite
class A(Base):
    def step(self, obs):
        return {}
class B(api.CompiledController):
    def step(self, obs):
        return {}
class C(compiled_module.CompiledController):
    def step(self, obs):
        return {}
class D(CompiledController):
    def step(self, obs):
        return {}
class E(Composite):
    def step(self, obs):
        return {}
class F(A):
    def step(self, obs):
        return {}
"""
    assert name_lines(source, ROOT / "mrm/control/interface/fixture.py") == []
    # without a path the relative imports cannot be resolved, so their subclasses keep the category rule.
    assert name_lines(source) == [16, 19]
    assert not [f for f in check_source(source) if f.rule == "function-alias"]


def test_a_class_named_like_a_root_is_a_root_only_in_its_defining_module():
    from linting.structure.check import ROOT

    source = """class BaseController:
    def step(self, obs):
        return {}
class Child(BaseController):
    def reset(self, spec):
        pass
"""
    assert name_lines(source, ROOT / "mrm/control/interface/observations.py") == []
    assert name_lines(source, ROOT / "mrm/control/interface/other.py") == [2, 5]


def test_real_controllers_and_adapters_keep_hooks_while_other_steps_need_a_category():
    import ast

    from linting.structure.check import ROOT

    def flagged(module, cls):
        path = ROOT / module
        source = path.read_text()
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == cls)
        hooks = {child.lineno: child.name for child in node.body if isinstance(child, ast.FunctionDef)
                 and child.name in {"reset", "step", "telemetry", "from_params", "load_factory_cal"}}
        assert hooks, f"{cls} defines no hook in {module}"
        return sorted(hooks[line] for line in name_lines(source, path) if line in hooks)

    for module, cls in [
        ("mrm/sim/vectors.py", "VectorRecorder"),
        ("mrm/control/interface/composite.py", "CompositeController"),
        ("mrm/sim/controller_link/handshake.py", "BridgeController"),
        ("mrm/control/interface/observations.py", "BaseController"),
        ("mrm/control/interface/compiled.py", "CompiledController"),
        ("mrm/control/fxp.py", "FxpPi"),
        ("mrm/control/baselines/mpc.py", "LinearMPC"),
        ("mrm/control/baselines/extremum_seeking.py", "ExtremumSeekingSine"),
        ("mrm/control/baselines/wdm_supervisor.py", "WdmSupervisor"),
    ]:
        assert flagged(module, cls) == [], cls
    for module, cls in [
        ("mrm/control/baselines/acquisition/sweep.py", "RampFSM"),
        ("mrm/control/lfsr.py", "Lfsr"),
        ("mrm/sim/kernel_ref.py", "ReferenceEngine"),
        ("mrm/control/interface/actions.py", "ActionValidator"),
    ]:
        # Exercise the prohibited spelling even after the implementation has adopted its category name.
        source = f"class {cls}:\n    def step(self, obs): return obs\n"
        assert name_lines(source, ROOT / module) == [2], cls

def test_transport_subclasses_implement_the_byte_stream_interface():
    from linting.structure.check import ROOT

    source = """from mrm.sim.controller_link.transport import Transport as ByteStream
class LocalStream(ByteStream):
    def send(self, data): pass
    def recv_exact(self, length): pass
    def close(self): pass
    def other(self): pass
class Unrelated:
    def send(self, data): pass
    def close(self): pass
"""
    assert name_lines(source, ROOT / "mrm/sim/bridge.py") == [6, 8, 9]


def test_nominal_view_exposes_leaves_as_a_property_for_device_readers():
    from linting.structure.check import ROOT

    source = "class NominalView:\n    @property\n    def leaves(self): return {}\n"
    assert name_lines(source, ROOT / "mrm/control/knowledge.py") == []
    assert name_lines(source, ROOT / "mrm/control/other.py") == [3]
    assert name_lines(source.replace("    @property\n", ""), ROOT / "mrm/control/knowledge.py") == [2]
