# Read YAML values consistently across device presets.
from __future__ import annotations

import re

import yaml


# safeLoader that also reads 1e6 and 1.0e6 as floats (YAML 1.1 needs a sign in the exponent).
class _Loader(yaml.SafeLoader):
    pass


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
                  |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
                  |[-+]?\.[0-9_]+(?:[eE][-+]?[0-9]+)?)$""", re.X),
    list("-+0123456789."))


# parse YAML text with `_Loader`.
def yaml_load(text: str):
    return yaml.load(text, Loader=_Loader)
