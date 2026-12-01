# check annotations that must resolve in the numerical modules at runtime.
from __future__ import annotations

import ast
from importlib import import_module
import re

import pytest

from linting.structure.check import ROOT, TARGETS


# resolve each annotation against the real module namespace, including compiled kernels and private methods.
@pytest.mark.parametrize("path", TARGETS, ids=lambda path: str(path.relative_to(ROOT)))
def test_function_type_contracts(path):
    module = import_module(".".join(path.relative_to(ROOT).with_suffix("").parts))
    source = path.read_text()
    lines = source.splitlines()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        args += [arg for arg in (node.args.vararg, node.args.kwarg) if arg is not None]
        assert all(arg.annotation is not None for arg in args), node.name
        assert node.returns is not None, node.name
        assert len({arg.lineno for arg in args}) == len(args), node.name
        for arg in args:
            eval(ast.unparse(arg.annotation), vars(module))
            pattern = rf'# {re.escape(arg.arg)} = [^\n]+ - type '
            assert re.search(pattern, lines[arg.lineno - 1]), (node.name, arg.arg)

        def check_return_type(annotation):
            if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
                check_return_type(annotation.left)
                check_return_type(annotation.right)
            elif (isinstance(annotation, ast.Subscript) and ast.unparse(annotation.value) == 'tuple'
                  and not any(isinstance(item, ast.Constant) and item.value is Ellipsis
                              for item in (annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]))):
                types = annotation.slice.elts if isinstance(annotation.slice, ast.Tuple) else [annotation.slice]
                assert len({item.lineno for item in types}) == len(types), node.name
                for item in types:
                    check_return_type(item)
            else:
                eval(ast.unparse(annotation), vars(module))
                assert re.search(r'# [\w\[\]]+ = [^\n]+ - type ', lines[annotation.lineno - 1]), node.name

        check_return_type(node.returns)
        assert ast.get_docstring(node) is None, node.name
        for statement in ast.walk(node):
            if isinstance(statement, ast.Return) and isinstance(statement.value, ast.Tuple):
                assert len({value.lineno for value in statement.value.elts}) == len(statement.value.elts), node.name
