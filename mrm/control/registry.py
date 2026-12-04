# select a controller by registered name or import path.
# assembly_controller reads an experiment's controller name and params.
# assembly_register_controller accepts a class, a factory or a package.module:Class path.
# an external controller can use an import path without registration.
# helper_resolve_controller loads built-in baselines on the first registry miss.
# their decorators add their names.
# the registry rejects truth_fed targets and factory results.
# the validation oracle reads hidden plant state and must remain outside the registered controller interface.
from __future__ import annotations

from functools import partial
import importlib
import re
from collections.abc import Callable, Mapping
from typing import Any

__all__ = ["RegistryError", "assembly_register_controller", "helper_unregister_controller", "helper_resolve_controller", "assembly_controller", "helper_available_controllers"]

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")       # a registered name is a lower-case identifier
# name -> class, factory or "module:Class" string (a string is imported on the first resolve)
_REGISTRY: dict[str, Any] = {
    "tlc": "mrm.control.tlc.controller:TlcController",
    "tlc_pi": "mrm.control.tlc.controller:TlcPiController",
    "tlc_arm2": "mrm.control.tlc.controller:TlcArm2Controller",
    "tlc_wdm": "mrm.control.tlc.hybrid:TlcWdmController",
    "tlc_software_strict_aligned_thermal_fade": "mrm.control.tlc.aligned_thermal_fade:AlignedThermalFadeStrictTLC",
    "composite": "mrm.control.api:CompositeController",
}
_RESOLVED: dict[str, Any] = {}                     # name or path -> the imported class or factory (cache)
_BUILTINS_LOADED = False
_BASELINES_PACKAGE = "mrm.control.baselines"     # imported once, on the first registry miss


# Unknown, duplicate or forbidden registry entry.
class RegistryError(KeyError):
    # show the message itself rather than the quoted key that KeyError would print.
    def __str__(
        self: RegistryError,  # self = error (mixed units) - lookup or registration failure reported to the controller author - type RegistryError
    ) -> str:  # return = message (1) - first error argument as text, or an empty string - type str
        # an error raised without arguments has no message to show.
        return str(self.args[0]) if self.args else ""


# Refuse a class or instance that reads the plant's true state (the oracle).
def _validation_not_truth_fed(
    name: str,  # name = registry key (1) - controller name or import path reported in the error - type str
    target: Any,  # target = implementation (1) - controller class, factory or constructed controller - type Any
) -> None:  # return = None - returns for a target without truth_fed and raises RegistryError otherwise - type None
    # the validation oracle reads hidden plant state and must remain outside the registered controller interface.
    if getattr(target, "truth_fed", False):
        raise RegistryError(f"{name!r} is Truth-fed (truth_fed = True); the oracle reads the true plant state, so it "
                            f"is not a registrable controller")


# install a controller target under a validated registry name and invalidate any earlier resolution.
def _assembly_register_target(
    target: Any,  # target = implementation (1) - controller class, factory, or deferred import path - type Any
    *,
    name: str,  # name = registry key (1) - lowercase identifier for this controller - type str
    overwrite: bool,  # overwrite = replace (1) - allow replacing a different implementation under the same name - type bool
) -> Any:  # return = implementation (1) - original target returned unchanged to support class decorators - type Any
    # import paths cannot reveal the class's knowledge requirements until they resolve.
    if not isinstance(target, str):
        _validation_not_truth_fed(name, target)
    previous = _REGISTRY.get(name)
    # registering the same target is idempotent, while replacing a different one requires an explicit request.
    if previous is not None and previous is not target and previous != target and not overwrite:
        raise RegistryError(f"controller {name!r} is already registered as {previous!r}")
    _REGISTRY[name] = target
    _RESOLVED.pop(name, None)
    return target


# register a class, factory, or module:Class path under a lowercase name.
# use assembly_register_controller("pi", PIController) or @assembly_register_controller("pi").
# reject invalid names and Truth-fed targets.
# a different existing target requires overwrite=True.
# registering clears the resolved-target cache.
def assembly_register_controller(
    name: str,  # name = registry key (1) - lowercase identifier for this controller - type str
    target: Any = None,  # target = implementation (1) - controller class, factory or module:Class path, or None for decorator use - type Any
    *,
    overwrite: bool = False,  # overwrite = replace (1) - allow replacing a different implementation under the same name - type bool
) -> Callable | Any:  # return = decorator or implementation (1) - registering decorator when target is None, otherwise target unchanged - type Callable or Any
    # a registered name is a lowercase identifier.
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise RegistryError(f"controller name {name!r} must be a lower-case identifier")

    # decorator syntax supplies the target only when Python finishes constructing the class.
    if target is None:
        return partial(_assembly_register_target, name=name, overwrite=overwrite)
    return _assembly_register_target(target, name=name, overwrite=overwrite)


# Remove `name` (no error if absent).
def helper_unregister_controller(
    name: str,  # name = registry key (1) - registered controller name to remove - type str
) -> None:  # return = None - remove name (no error if absent) - type None
    _REGISTRY.pop(name, None)
    _RESOLVED.pop(name, None)


# Import the object named by `"package.module:Class"` (the attribute part may be dotted).
def _helper_import_path(
    path: str,  # path = import path (1) - package.module:Class text whose attribute part may be dotted - type str
) -> Any:  # return = implementation (1) - object found at the attribute path inside the imported module - type Any
    module_name, _, attribute_path = path.partition(":")
    # both the module and the attribute must be named on either side of the colon.
    if not module_name or not attribute_path:
        raise RegistryError(f"{path!r}: expected 'package.module:Class'")
    # an unimportable module is reported as a registry error naming the path.
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        # the original import chain is suppressed in favor of the path that requested it.
        raise RegistryError(f"{path!r}: cannot import {module_name!r} ({e})") from None
    target = module
    # follow each dotted attribute from the module to the requested object.
    for part in attribute_path.split("."):
        # a missing attribute is reported as a registry error naming the path.
        try:
            target = getattr(target, part)
        except AttributeError:
            # the attribute lookup chain is suppressed in favor of the path that requested it.
            raise RegistryError(f"{path!r}: {module_name!r} has no attribute {attribute_path!r}") from None
    return target


# import baselines once so their registration decorators run.
# ignore a missing package in the expected import chain.
# expose missing dependencies or errors inside a baseline module, and allow a later import retry for that failure.
def _io_load_builtins(
) -> None:  # return = None - import baselines once so their registration decorators run - type None
    global _BUILTINS_LOADED
    # the baselines are imported once, on the first registry miss.
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    parts = _BASELINES_PACKAGE.split(".")
    # every prefix of the baselines package path is part of the expected import chain.
    package_chain = {".".join(parts[:i]) for i in range(1, len(parts) + 1)}    # mrm, mrm.control, mrm.control.baselines
    # a missing package in the expected import chain is ignored.
    try:
        importlib.import_module(_BASELINES_PACKAGE)
    except ModuleNotFoundError as e:   # only a missing package is silent - a broken baseline module must surface
        # a missing dependency inside a baseline module surfaces, and a later call may retry the import.
        if e.name not in package_chain:
            _BUILTINS_LOADED = False
            # the cleared flag allows the retry, and the original error reaches the caller.
            raise


# the class (or factory) for a registered name or a "module:Class" path.
def helper_resolve_controller(
    name_or_path: str,  # name_or_path = controller (1) - registered name or package.module:Class import path - type str
) -> Any:  # return = implementation (1) - controller class or factory that is not Truth-fed - type Any
    # only a non-empty string can name a registry entry or an import path.
    if not isinstance(name_or_path, str) or not name_or_path:
        raise RegistryError(f"controller name must be a non-empty string, got {name_or_path!r}")
    # a name or path resolved earlier is returned from the cache.
    if name_or_path in _RESOLVED:
        return _RESOLVED[name_or_path]
    target = _REGISTRY.get(name_or_path)
    # a registry miss on a plain name loads the built-in baselines, whose decorators add their names.
    if target is None and ":" not in name_or_path:
        _io_load_builtins()
        target = _REGISTRY.get(name_or_path)
    # a name that is still unregistered is accepted only as an import path.
    if target is None:
        # an external controller can use an import path without registration.
        if ":" in name_or_path:
            target = name_or_path
        else:
            # a plain name that no registration supplied is unknown.
            raise RegistryError(f"unknown controller {name_or_path!r}; registered: {helper_available_controllers()}; or give "
                                f"'package.module:Class'")
    # a string target is imported on the first resolve, while a class or factory is used directly.
    obj = _helper_import_path(target) if isinstance(target, str) else target
    _validation_not_truth_fed(name_or_path, obj)
    _RESOLVED[name_or_path] = obj
    return obj


# construct a controller from its name or import path and parameter mapping.
# use from_params when available.
# otherwise pass params as one mapping to a BaseController subclass, or as keyword arguments to another target.
# reject a Truth-fed factory result.
def assembly_controller(
    name_or_path: str,  # name_or_path = controller (1) - registered name or package.module:Class import path - type str
    params: Mapping[str, Any] | None = None,  # params = settings (controller units) - experiment controller parameters, or None for none - type Mapping[str, Any] or None
) -> Any:  # return = controller (1) - constructed controller instance that is not Truth-fed - type Any
    from mrm.control.api import BaseController
    target = helper_resolve_controller(name_or_path)
    params = dict(params or {})
    # use from_params when available.
    if hasattr(target, "from_params") and callable(target.from_params):
        controller = target.from_params(params)
    elif isinstance(target, type) and issubclass(target, BaseController):
        # a BaseController subclass receives params as one mapping.
        controller = target(params)
    else:
        # any other target receives params as keyword arguments.
        controller = target(**params)
    _validation_not_truth_fed(name_or_path, controller)      # a factory may return a Truth-fed instance
    return controller


# Registered names, built-ins included, sorted.
def helper_available_controllers() -> list[str]:  # return = names (1) - registered controller names including built-ins, sorted - type list[str]
    _io_load_builtins()
    return sorted(_REGISTRY)
