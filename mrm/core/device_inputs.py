# Read values and identities from the device providers accepted by public run and controller interfaces.
from __future__ import annotations

from collections.abc import Callable
from typing import Any


# Choose the value reader supplied by a resolved device, a controller view or an ordinary mapping.
def helper_design_getter(
    design: Any,  # design = provider (1) - device record, nominal controller view or mapping of configuration paths - type Any
    *,
    si: bool = False,  # si = convert (1) - request a provider that supplies values in SI units - type bool scalar
) -> (
    Callable | None  # return = lookup (1) - provider's lookup method in the requested units, or None when unavailable - type Callable or None
):
    # Resolved devices offer separate unit-preserving and SI lookups. The controller interface also accepts plain providers.
    if si:
        return getattr(design, "helper_value_in_si", None) or getattr(design, "si", None)
    # Standard mappings and nominal controller views expose their native-unit lookup as get.
    return getattr(design, "helper_device_value", None) or getattr(design, "get", None)


# Read the identity supplied by a resolved device or by a controller's external design provider.
def helper_design_fingerprint(
    design: Any,  # design = provider (1) - resolved device, controller view or external nominal-design object - type Any
) -> (
    str | None  # return = fingerprint (1) - provider's content identity, or None when it supplies none - type str or None
):
    method = getattr(design, "helper_device_fingerprint", None)
    # External providers and controller views can implement the published fingerprint protocol.
    if method is None:
        method = getattr(design, "fingerprint", None)
    # Only a provider that can compute an identity may supply a key for cached model results.
    return method() if callable(method) else None
