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
