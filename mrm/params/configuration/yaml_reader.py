# Read YAML values consistently across device presets.
from __future__ import annotations

import re
from typing import Any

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


# Decode a device document so scientific notation such as 1e6 becomes a numeric value.
def io_read_yaml(
    text: str,  # text = source (1) - YAML document as supplied by the reader - type str scalar
) -> (
    Any  # return = value (mixed units) - decoded mappings, sequences or scalar represented by the YAML - type Any
):
    return yaml.load(text, Loader=_Loader)
