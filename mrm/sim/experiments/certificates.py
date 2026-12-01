"""Identify the physical setup covered by a speed comparison and read its saved certificate."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from mrm.params.config import Config
from mrm.scenarios.convergence import ConvergenceCertificate
from mrm.sim.manifest import packing_json_value
from .settings import ExperimentError


# compression convergence
# hash the config, start state, world definitions and scoring settings covered by a certificate.
# omit the experiment section and scenario.time_compression.
# this lets one certificate cover another duration or compression factor with the same plant, controller and scenario.
# `worlds` holds batch, uncertainty, variation, seeds and score_from_s.
# a nominal-world certificate cannot cover sampled worlds.
def helper_plant_fingerprint(
    cfg: Config,  # cfg = device (mixed units) - resolved settings for this particular set of overrides and physical inputs - type Config
    start: str,  # start = state (1) - selected heater and thermal initialization protocol - type str scalar
    worlds: Mapping | None = None,  # worlds = population (mixed units) - sampled inputs, controller, seeds and scoring conditions covered by a speed comparison - type Mapping | None
) -> (
    str  # return = identity (1) - stable SHA-256 digest for matching the physical setup and world selections - type str scalar
):
    tree = cfg.packing_device_tree()
    tree.pop("experiment", None)
    # The scenario speed is the variable being tested. Keep the rest of the disturbance in the identity.
    if isinstance(tree.get("scenario"), dict):
        tree["scenario"].pop("time_compression", None)
    blob = json.dumps({"tree": tree, "start": start, "worlds": packing_json_value(dict(worlds or {}))}, sort_keys=True,
                      default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


# a ConvergenceCertificate from a run directory or its convergence.json (a relative path is relative to the working directory).
def io_read_compression_certificate(
    path: str | Path,  # path = location (1) - path to a saved run directory or its convergence JSON file - type str | Path
) -> (
    ConvergenceCertificate  # return = certificate (mixed units) - verified record format naming tested speeds, comparisons and software identity - type ConvergenceCertificate
):
    p = Path(path)
    # The CLI accepts the result directory printed by a convergence run.
    if p.is_dir():
        # A directory stores this evidence in its convergence JSON record.
        p = p / "convergence.json"
    # A saved comparison must exist before its tested speeds can be reused.
    if not p.exists():
        # Report the actual file the experiment attempted to read.
        raise ExperimentError(f"no convergence certificate at {p}")
    # Load the saved measurements without changing the original run.
    with open(p) as f:
        d = json.load(f)
    cert = d.get("certificate")
    # A failed set of comparisons can have a report without a certificate.
    if not cert:
        # Refuse acceleration because this file supplies no passing comparison.
        raise ExperimentError(f"{p}: the convergence experiment did not produce a certificate (it failed)")
    # Reconstruct the typed record for the separate setup, speed and engine checks.
    return ConvergenceCertificate.assembly_recorded_certificate(cert)
