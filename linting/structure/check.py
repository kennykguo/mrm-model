# check whether physics functions explain their inputs, outputs and decisions locally.
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import resolve_name
import io
from pathlib import Path
import re
import tokenize
import tomllib
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
RULES = tomllib.loads(Path(__file__).with_name("rules.toml").read_text())
SOURCE_DIRECTORY = ROOT / RULES["scope"]["directory"]
TARGETS = tuple(sorted(SOURCE_DIRECTORY.rglob("*.py")))
if not TARGETS:
    raise ValueError(f"no Python modules found in the configured scope - {SOURCE_DIRECTORY}")
CATEGORIES = RULES["categories"]
MAX_STATEMENTS_PER_EXPLANATION = RULES["comments"]["max_statements_per_explanation"]
FUNCTION_NAME = re.compile(r"_?([a-z]+)_([a-z][a-z0-9]*(?:_[a-z0-9]+)*)")
VERB_CATEGORIES = {verb: category for category, spec in CATEGORIES.items() for verb in spec["exclusive_verbs"]}
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
# Python and dataclasses look up these methods by their protocol name.
PROTOCOL_METHODS = frozenset({"__init__", "__post_init__", "__getattr__", "__dir__", "__getitem__", "__len__", "__repr__", "__str__",
                              "__iter__", "__enter__", "__exit__", "__eq__", "__hash__"})
# The simulator, registry and runner call these methods by name on the published controller classes and their adapters.
CONTROLLER_CLASSES = frozenset({
    "mrm.control.interface.observations.Controller", "mrm.control.interface.observations.BaseController",
    "mrm.control.interface.compiled.CompiledController", "mrm.sim.vectors.VectorRecorder",
    "mrm.control.interface.composite.CompositeController", "mrm.sim.controller_link.handshake.BridgeController",
})
CONTROLLER_METHODS = frozenset({"reset", "step", "telemetry", "load_factory_cal"})
# These readers call a specific interface by name. Other methods on the same class still require a category.
NAMED_METHODS = {
    "mrm.validation.oracle.Oracle": {"reset", "step", "telemetry"},
    "mrm.validation.sensitivity.SobolResult": {"to_dict"},
    "mrm.sim.controller_link.handshake.BridgeController": {"close"},
}
TRANSPORT_CLASS = frozenset({"mrm.sim.controller_link.transport.Transport"})
SHAPE = re.compile(r"(?:shape|capacity at least|broadcast to)\s*\(([^)]*)\)")
AXIS = re.compile(r"\b[A-Z](?:_[a-z]+)?\b")
NUMERICAL_CALLS = {
    "abs", "cos", "diff", "dot", "einsum", "exp", "expm1", "interp", "log", "log1p",
    "matmul", "maximum", "minimum", "norm", "prod", "sin", "solve", "sqrt", "sum",
}


@dataclass(frozen=True)
class Finding:
    line: int
    rule: str
    reason: str


# exclude reader marks, tooling directives, category tags and signature contracts.
def meaningful(comment: str) -> bool:
    return (
        comment.startswith("# ")
        and len(re.findall(r"[A-Za-z]+", comment)) >= 3
        and not comment.startswith(("# type:", "# noqa", "# axes -", "# todo", "# TODO", "# (todo)"))
        and not re.fullmatch(r"# [a-z]+ function\.?", comment)
        and " - type " not in comment
        and not re.match(r"# (?:see |same as |as above|as below|similar to )", comment, re.I)
    )


def is_calculation(node):
    if isinstance(node, ast.BinOp):
        return True
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            return node.func.attr in NUMERICAL_CALLS
        if isinstance(node.func, ast.Name):
            return node.func.id in NUMERICAL_CALLS
    return False


def value_math(node):
    """Walk a calculated value, ignoring address arithmetic inside an array index."""
    yield node
    if isinstance(node, ast.Subscript):
        yield from value_math(node.value)
    else:
        for child in ast.iter_child_nodes(node):
            yield from value_math(child)


def is_additional_math_call(node):
    if not isinstance(node, ast.Call):
        return False
    name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
    return name in {
        "acos", "angle", "arctan2", "ceil", "clip", "conj", "conjugate", "cosh", "cumsum",
        "erf", "erfc", "erfcinv", "exp2", "floor", "hypot", "log10", "log2", "max", "mean",
        "min", "power", "round", "sinh", "square", "std", "tan", "tanh", "trapz", "var", "vdot",
    }


def greek_names(comment):
    for char in set(comment):
        name = unicodedata.name(char, "")
        if name.startswith("GREEK ") and ("LETTER " in name or name.endswith(" SYMBOL")):
            letter = unicodedata.normalize("NFKC", char).casefold()
            canonical = unicodedata.name(unicodedata.normalize("NFD", letter)[0], "")
            if " LETTER " in canonical:
                word = canonical.split(" LETTER ")[1].lower()
                yield char, "lambda" if word == "lamda" else word


def is_derivative_product(node):
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Mult):
        return False

    def slope_axes(factor):
        if isinstance(factor, ast.Subscript):
            factor = factor.value
        if isinstance(factor, ast.BinOp) and isinstance(factor.op, ast.Mult):
            return slope_axes(factor.left) + slope_axes(factor.right)
        if isinstance(factor, (ast.Name, ast.Attribute)):
            name = factor.id if isinstance(factor, ast.Name) else factor.attr
            match = re.fullmatch(r"d_?(.+?)_d_?(.+)", name)
            if match:
                # Unit suffixes describe the result, not the variable of differentiation.
                axis = re.sub(r"_(?:w|m|rad|v|a|hz|per_k)$", "", match[2])
                return [(match[1], axis)]
        return []

    # dP/dy times dy/dT composes through y. two arbitrary slopes need not compose.
    for numerator, denominator in slope_axes(node.left):
        for other_num, other_den in slope_axes(node.right):
            if denominator == other_num or other_den == numerator:
                return True
    return False


def assigned_symbols(function):
    """Single-letter locals introduced by assignment, including tuple unpacking."""
    seen = {arg.arg for arg in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)}
    assignments = sorted((n for n in ast.walk(function) if isinstance(n, (ast.Assign, ast.AnnAssign))),
                         key=lambda n: n.lineno)
    for statement in assignments:
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        for target in targets:
            for name in ast.walk(target):
                if (isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
                        and re.fullmatch("[A-Za-z]", name.id) and name.id not in seen):
                    seen.add(name.id)
                    yield statement.lineno, name.id


class Checker:
    def __init__(self, source: str):
        self.lines = source.splitlines()
        self.comments = {
            token.start[0]: token.string
            for token in tokenize.generate_tokens(io.StringIO(source).readline)
            if token.type == tokenize.COMMENT
        }
        self.findings = []

    def report(self, line, rule, reason):
        self.findings.append(Finding(line, rule, reason))

    def header(self, node):
        line = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)]) - 1
        comments = []
        while line > 0 and self.lines[line - 1].strip().startswith("#"):
            comments.append(self.lines[line - 1].strip())
            line -= 1
        return comments

    def contract(self, node, name):
        comment = self.comments.get(node.lineno, "")
        if re.search(r"(?:defined|described|shown) (?:above|below|elsewhere)", comment, re.I):
            self.report(node.lineno, "local", f"define {name} here so its contract stands alone")
        key = re.escape(name)
        if name.startswith("return"):
            key = rf"(?:{key}|(?!return\b)[A-Za-z_]\w*)"
        pattern = rf"^# {key} = (?:None|.+?\([^)]*\).*) - .+ - type .+"
        if not re.fullmatch(pattern, comment):
            self.report(node.lineno, "contract", f"define {name} with symbol, units, meaning and storage type")
            return
        storage = comment.split(" - type ")[-1]
        annotation = node.annotation if isinstance(node, ast.arg) else node
        if isinstance(annotation, ast.Name):
            declared = annotation.id
            if declared in {"float", "int", "complex", "bool", "str"} and not re.match(rf"{declared}\b", storage):
                self.report(node.lineno, "storage", f"the storage description of {name} must agree with {declared}")
            precision = re.fullmatch(r"(Float64|Int64|Complex128|Bool)(?:Array|Vector)", declared)
            if precision and not re.search(rf"\b{precision[1]}\b", storage, re.I):
                self.report(node.lineno, "storage", f"the storage description of {name} must include {precision[1].lower()}")
        if re.search(r'ndarray|array-like|numpy array', storage, re.I):
            if not re.search(r'shape|capacity|length|broadcast|\([A-Z]\w*,|same size', comment, re.I):
                self.report(node.lineno, "shape", f"declare the axes or broadcasting rule for {name}")

    def return_contracts(self, node, name="return"):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            # a union of tuples describes alternate sets of returned values.
            if any(isinstance(part, ast.Subscript) and ast.unparse(part.value) == "tuple"
                   for part in (node.left, node.right)):
                self.return_contracts(node.left)
                self.return_contracts(node.right)
                return
        if isinstance(node, ast.Subscript) and ast.unparse(node.value) == "tuple" and isinstance(node.slice, ast.Tuple):
            items = node.slice.elts
            if not any(isinstance(item, ast.Constant) and item.value is Ellipsis for item in items):
                if len({item.lineno for item in items}) != len(items):
                    self.report(node.lineno, "signature", "declare each returned quantity on its own line")
                for index, item in enumerate(items):
                    self.contract(item, f"return[{index}]")
                return
        self.contract(node, name)

    def function(self, node, protocol=False):
        header = self.header(node)
        if node.name.lstrip("_").startswith("physics_"):
            self.physics_math(node, header)
        if not any(meaningful(comment) for comment in header):
            self.report(node.lineno, "purpose", "explain what this function does above its first decorator or definition")
        match = FUNCTION_NAME.fullmatch(node.name)
        if protocol:
            pass
        elif match is None or match[1] not in CATEGORIES:
            self.report(node.lineno, "name", "start with a registered category followed by a descriptive snake_case name")
        else:
            role, subject = match.groups()
            verb = subject.split("_", 1)[0]
            required_role = VERB_CATEGORIES.get(verb)
            if required_role is not None and required_role != role:
                self.report(node.lineno, "category", f"the verb {verb} belongs to {required_role}")
        if ast.get_docstring(node) is not None:
            self.report(node.lineno, "summary", "write the summary above the definition using # comments")
        args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        args.extend(arg for arg in (node.args.vararg, node.args.kwarg) if arg)
        if len({arg.lineno for arg in args}) != len(args):
            self.report(node.lineno, "signature", "put each parameter on its own line")
        for arg in args:
            if arg.annotation is None:
                self.report(arg.lineno, "type", f"annotate {arg.arg}")
            self.contract(arg, arg.arg)
        signature = "\n".join(self.lines[node.lineno - 1:node.body[0].lineno - 1])
        axes = {axis for shape in SHAPE.findall(signature) for axis in AXIS.findall(shape)}
        definitions = " ".join(comment for comment in header if comment.startswith("# axes -"))
        for axis in sorted(axes):
            if not re.search(rf"\b{axis} = [a-zA-Z]", definitions):
                self.report(node.lineno, "axis", f"define the array axis {axis} in this function's header")
        annotation = node.returns
        if annotation is None:
            self.report(node.lineno, "type", "annotate the return type")
        else:
            self.return_contracts(annotation)
        for statement in ast.walk(node):
            if statement is not node and isinstance(statement, FUNCTIONS):
                self.report(statement.lineno, "nested", "move the nested function to module or class scope")
            if isinstance(statement, ast.Return) and isinstance(statement.value, ast.Tuple):
                items = statement.value.elts
                if len({item.lineno for item in items}) != len(items):
                    self.report(statement.lineno, "return", "write each returned value on a separate line")
        self.suite(node.body, node, main=True)

    def physics_math(self, function, header):
        first = min([function.lineno, *(d.lineno for d in function.decorator_list)]) - len(header)
        comments = {n: self.comments[n] for n in range(first, function.end_lineno + 1) if n in self.comments}
        local_words = " ".join(comments.values()).lower()
        for line, symbol in assigned_symbols(function):
            definition = rf"(?<!\w){symbol}\s+(?:=|is|counts|denotes|represents)\s+\S"
            if not any(re.search(definition, comment) for comment in comments.values()):
                self.report(line, "math-symbol", f"define {symbol} in local words, for example '{symbol} is ...'")
        identifiers = ((n.lineno, n.id if isinstance(n, ast.Name) else n.arg)
                       for n in ast.walk(function) if isinstance(n, (ast.Name, ast.arg)))
        reported_symbols = set()
        for line, usage in (*comments.items(), *identifiers):
            for symbol, name in greek_names(usage):
                if symbol in reported_symbols:
                    continue
                if not re.search(rf"(?<![a-z]){name}(?![a-z])", local_words):
                    reported_symbols.add(symbol)
                    self.report(line, "greek-name", f"spell out {symbol} as {name} and define its physical meaning here")

        for statement in ast.walk(function):
            if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Return, ast.Expr, ast.AugAssign)):
                value = statement.value
            elif isinstance(statement, (ast.If, ast.While)):
                value = statement.test
            else:
                continue
            if value is None:
                continue
            terms = list(value_math(value))
            if not (any(is_calculation(term) or is_additional_math_call(term) for term in terms)
                    or isinstance(statement, ast.AugAssign)):
                continue
            line = statement.lineno
            start = line
            while start > 1 and self.lines[start - 2].lstrip().startswith("#"):
                start -= 1
            explanation = " ".join(comments[n] for n in range(start, value.end_lineno + 1)
                                   if n in comments and meaningful(comments[n]))
            if not explanation:
                self.report(line, "physics-math", "explain this mathematical operation beside the expression")
            if any(is_derivative_product(term) for term in terms) and "chain rule" not in explanation.lower():
                self.report(line, "chain-rule", "name the chain rule and identify the intermediate quantity")

    # inspect each branch independently so a sibling branch cannot supply its explanation.
    def suite(self, statements, owner, main=False):
        previous = statements[0].lineno - 2
        run = 0
        explained = False
        for index, statement in enumerate(statements):
            line = statement.lineno
            suites = [value for _, value in ast.iter_fields(statement)
                      if isinstance(value, list) and value and isinstance(value[0], ast.stmt)]
            if isinstance(statement, (ast.Try, ast.TryStar)):
                suites.extend(handler.body for handler in statement.handlers)
            if isinstance(statement, ast.Match):
                suites.extend(case.body for case in statement.cases)
            header_end = min((suite[0].lineno - 1 for suite in suites), default=statement.end_lineno)
            if any(not self.lines[i - 1].strip() for i in range(previous + 1, line)):
                explained = False
            documented = any(meaningful(self.comments.get(i, "")) for i in range(previous + 1, header_end + 1))
            exit_path = isinstance(statement, (ast.Return, ast.Raise, ast.Break, ast.Continue))
            early = exit_path and (not main or index < len(statements) - 1)
            primary = statements is getattr(owner, "body", None)
            if not main and index == 0 and primary and early:
                documented |= any(meaningful(self.comments.get(i, "")) for i in (owner.lineno - 1, owner.lineno))
            if not main and index == 0 and not primary:
                # elif is its own if statement. else, except, finally and case need a local rationale.
                if not documented:
                    self.report(line, "branch", "explain the outcome of this alternative path")
            if (suites or early) and not documented:
                self.report(line, "path", "explain the decision or why this exit is valid")
            if not suites and any(isinstance(n, ast.IfExp) for n in ast.walk(statement)) and not documented:
                self.report(line, "choice", "explain why the calculation selects between these inputs")
            if (isinstance(statement, ast.Return) and isinstance(statement.value, ast.Call)
                    and isinstance(statement.value.func, ast.Name) and not documented and not explained
                    and len(statements) == 1 and main):
                self.report(line, "delegation", "explain what result this call supplies to the caller")
            if documented:
                run = 0
                explained = True
            # arithmetic needs a rationale within the calculation, including short functions.
            if not suites and not explained and any(is_calculation(n) for n in ast.walk(statement)):
                self.report(line, "math", "explain what this calculation means within the function body")
                explained = True
            run += 1
            if run > MAX_STATEMENTS_PER_EXPLANATION:
                self.report(line, "block", "explain the next calculation or state change")
                run = 1
            for suite in suites:
                self.suite(suite, statement)
            previous = statement.end_lineno
            if suites:
                explained = False


def import_bindings(node, package):
    if isinstance(node, ast.Import):
        return {item.asname or item.name.split(".")[0]: item.name if item.asname else item.name.split(".")[0]
                for item in node.names}
    prefix = "." * node.level + (node.module or "")
    if node.level:
        if not package:
            return {}
        try:
            prefix = resolve_name(prefix, package)
        except ImportError:
            return {}
    return {item.asname or item.name: f"{prefix}.{item.name}" for item in node.names}


@dataclass
class ModuleBindings:
    imports: dict[str, str]
    functions: set[str]
    class_bases: dict[str, list[str]]


@lru_cache
def package_bindings(module):
    """Read declarations without importing model code or starting an offline solver."""
    if module.split(".")[0] != "mrm":
        return ModuleBindings({}, set(), {})
    base = ROOT.joinpath(*module.split("."))
    path = base.with_suffix(".py")
    if not path.is_file():
        path = base / "__init__.py"
    if not path.is_file():
        return ModuleBindings({}, set(), {})
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    imports, functions, classes = {}, set(), {}
    try:
        tree = ast.parse(path.read_bytes())
    except SyntaxError:
        return ModuleBindings({}, set(), {})
    for node in tree.body:
        if isinstance(node, FUNCTIONS):
            functions.add(node.name)
        elif isinstance(node, ast.ClassDef):
            classes[node.name] = [ast.unparse(base) for base in node.bases]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.update(import_bindings(node, package))
    return ModuleBindings(imports, functions, classes)


def imported_definition(name, *, find_class=False):
    """Follow re-exports until a package module defines the requested function or class."""
    seen = set()
    while name and name not in seen:
        seen.add(name)
        module, _, local = name.rpartition(".")
        bindings = package_bindings(module)
        declarations = bindings.class_bases if find_class else bindings.functions
        if local in declarations:
            return name
        name = bindings.imports.get(local)
    return None


def inherits_interface(bases, module, bindings, roots, seen=frozenset()):
    """Report whether a base resolves through package imports and local subclasses to a specified interface."""
    for base in bases:
        head, dot, tail = base.partition(".")
        # a class defined in this module is followed here. a name that resolves nowhere is not a controller.
        if base in bindings.class_bases:
            name, parent = f"{module}.{base}", bindings
        elif head in bindings.imports:
            name = imported_definition(bindings.imports[head] + dot + tail, find_class=True)
            parent = None
        else:
            continue
        if name in roots:
            return True
        if name and name not in seen:
            parent_module, _, local = name.rpartition(".")
            parent = parent or package_bindings(parent_module)
            if inherits_interface(parent.class_bases[local], parent_module, parent, roots, seen | {name}):
                return True
    return False


def forwarded_function(node, functions, *, method=False):
    """Recognize a second name that calls the same function or bound method with every original argument."""
    if not isinstance(node, ast.FunctionDef) or node.name.startswith("__"):
        return None
    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return None
    call = body[0].value
    if not isinstance(call, ast.Call) or call.keywords:
        return None
    parameters = node.args.args
    if method:
        if (not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name)
                or not parameters or call.func.value.id != parameters[0].arg
                or any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in node.decorator_list)):
            return None
        target = functions.get(call.func.attr)
    elif isinstance(call.func, ast.Name):
        target = functions.get(call.func.id)
    else:
        return None
    if target is None or target is node:
        return None
    args = node.args
    other = target.args
    # Added defaults, keyword-only conventions or a different decorator can give a wrapper distinct behavior.
    if any(a.vararg or a.kwarg or a.kwonlyargs or a.defaults or a.posonlyargs for a in (args, other)):
        return None
    if [ast.dump(d) for d in node.decorator_list] != [ast.dump(d) for d in target.decorator_list]:
        return None
    passed = [a.id if isinstance(a, ast.Name) else None for a in call.args]
    if passed == [a.arg for a in parameters[int(method):]] and len(parameters) == len(other.args):
        return target.name
    return None


def check_source(source, path=None):
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [Finding(error.lineno or 1, "syntax", error.msg)]
    checker = Checker(source)
    line_count = len(source.splitlines())
    limit = RULES["modules"]["max_lines"]
    if line_count > limit:
        checker.report(limit + 1, "module-size", f"{line_count} lines exceed {limit}; split this module by responsibility")
    # Python looks up __getattr__ and __dir__ on modules. Other protocol names here belong to classes.
    protocol_functions = {node for node in tree.body if isinstance(node, FUNCTIONS)
                          and node.name in {"__getattr__", "__dir__"}}
    for scope in [tree, *(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef))]:
        if isinstance(scope, ast.ClassDef):
            protocol_functions.update(node for node in scope.body if isinstance(node, FUNCTIONS)
                                      and node.name in PROTOCOL_METHODS)
        defined = {n.name: n for n in scope.body if isinstance(n, ast.FunctionDef)}
        for node in defined.values():
            target = forwarded_function(node, defined, method=isinstance(scope, ast.ClassDef))
            if target:
                checker.report(node.lineno, "function-alias", f"use {target} directly instead of forwarding through {node.name}")
    package = module = ""
    if path is not None and path.resolve().is_relative_to(ROOT):
        package = ".".join(path.resolve().parent.relative_to(ROOT).parts)
        module = package if path.stem == "__init__" else f"{package}.{path.stem}"
    imports = {}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.update(import_bindings(node, package))
    # read this source rather than the saved file so fixtures and unsaved edits resolve their own classes.
    local = ModuleBindings(imports, set(), {node.name: [ast.unparse(base) for base in node.bases]
                              for node in tree.body if isinstance(node, ast.ClassDef)})
    for scope in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
        bases = [ast.unparse(base) for base in scope.bases]
        qualified = f"{module}.{scope.name}" if scope in tree.body else None
        if qualified:
            hooks = NAMED_METHODS.get(qualified, ())
            protocol_functions.update(node for node in scope.body if isinstance(node, FUNCTIONS) and node.name in hooks)
        if qualified == "mrm.control.knowledge.NominalView":
            # Device inputs expose leaf records as an attribute on Config and on the restricted controller view.
            protocol_functions.update(node for node in scope.body if isinstance(node, FUNCTIONS) and node.name == "leaves"
                                      and any(isinstance(d, ast.Name) and d.id == "property" for d in node.decorator_list))
        if qualified in TRANSPORT_CLASS or inherits_interface(bases, module, local, TRANSPORT_CLASS):
            protocol_functions.update(node for node in scope.body if isinstance(node, FUNCTIONS)
                                      and node.name in {"send", "recv_exact", "close"})
        if qualified in CONTROLLER_CLASSES or inherits_interface(bases, module, local, CONTROLLER_CLASSES):
            # the registry calls from_params on the class itself, so only a class method keeps that name.
            protocol_functions.update(node for node in scope.body if isinstance(node, FUNCTIONS) and (
                node.name in CONTROLLER_METHODS or node.name == "from_params"
                and any(isinstance(d, ast.Name) and d.id == "classmethod" for d in node.decorator_list)))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            bindings = import_bindings(node, package)
            for item in node.names:
                if item.asname and item.name != item.asname and imported_definition(bindings.get(item.asname)):
                    checker.report(node.lineno, "function-alias", f"import {item.name} under its own name")
    local_methods = {f"{node.name}.{child.name}" for node in tree.body if isinstance(node, ast.ClassDef)
                     for child in node.body if isinstance(child, FUNCTIONS)}
    for scope in [tree, *(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef))]:
        # Local variables may hold callbacks. A second name in the module or class creates a second API.
        functions = {node.name for node in scope.body if isinstance(node, FUNCTIONS)}
        for statement in scope.body:
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)) or not isinstance(statement.value, (ast.Name, ast.Attribute)):
                continue
            rhs = ast.unparse(statement.value)
            head, dot, tail = rhs.partition(".")
            if rhs not in functions and rhs not in local_methods and (
                head not in imports or not imported_definition(imports[head] + dot + tail)
            ):
                continue
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id != rhs.rsplit(".", 1)[-1]:
                    checker.report(statement.lineno, "function-alias",
                                   f"use {rhs} at its callers and remove the name {target.id}")
                    functions.add(target.id)
    for node in ast.walk(tree):
        if isinstance(node, FUNCTIONS):
            checker.function(node, protocol=node in protocol_functions)
        elif isinstance(node, ast.Lambda):
            checker.report(node.lineno, "nested", "give this calculation a named module or class function")
    return sorted(checker.findings, key=lambda finding: finding.line)


def main():
    parser = argparse.ArgumentParser(description="Check function contracts, calculations and control flow for local explanations.")
    parser.add_argument("paths", nargs="*", type=Path, default=TARGETS)
    findings = 0
    for path in parser.parse_args().paths:
        if path.suffix != ".py" or not path.is_file():
            parser.error(f"expected an existing Python source file - {path}")
        try:
            with tokenize.open(path) as stream:
                source = stream.read()
        except (OSError, UnicodeError, SyntaxError) as error:
            parser.error(f"cannot read {path} - {error}")
        for finding in check_source(source, path):
            print(f"{path}:{finding.line}: {finding.rule} - {finding.reason}")
            findings += 1
    print(f"{findings} readability findings")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
