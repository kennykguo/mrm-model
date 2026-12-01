# Historical preset test adapter

Earlier closure tests supplied missing-file fallback behavior by temporarily replacing the parameter loader. The production loader now handles missing solver data and records the selected alternative. The former adapter and its drift checks are preserved below as a record of how the old tests worked. The active [preset closure tests](../../tests/closure/test_presets.py) exercise the production loader directly.

```python
# ----------------------------------------------------------------------------------------------------- fallback adapter

def _artefact_missing(err: Exception) -> bool:
    """True only for an artefact FILE that does not exist (a bad sha256, sidecar or key stays an error)."""
    return "not found under" in str(err)


def patched_make_leaf(path: str, d: dict, origin: list[str], cfg, errs: list[str]):
    """``mrm.params.config._make_leaf`` plus the artefact fallback, for a loader without it.

    When the ``from:`` artefact file does not exist and the leaf has an alternative named ``fallback`` (a mapping with
    a ``value``), the leaf takes that alternative's value, provenance, generation and source, ``selected_alt`` is
    ``fallback``, and a warning names the missing artefact. Everything else is a copy of the loader's code."""
    d = dict(d)
    art = None
    val = d.get("value")
    spec = d.get("from")
    at = d.get("at")
    fell_back = False
    if isinstance(val, dict) and "from" in val:
        spec = val["from"]
        at = val.get("at", at)
    if spec is not None:
        try:
            val, art = pconfig.io_read_solver_value(spec, at, cfg.data_root)
        except pconfig.ArtefactError as e:
            fb = (d.get("alternatives") or {}).get(FALLBACK)
            if _artefact_missing(e) and isinstance(fb, dict) and "value" in fb:
                val = fb["value"]
                for f in ("provenance", "generation", "source"):
                    if fb.get(f) is not None:
                        d[f] = fb[f]
                fell_back = True
                cfg.warnings.append(f"{path}: {e}; using its '{FALLBACK}' alternative {val!r} "
                                    f"({d.get('provenance')}) until the artefact exists")
            else:
                errs.append(f"{path}: {e}")
                val = None
        if not fell_back:
            if "provenance" not in d:
                d["provenance"] = art["provenance"] if art is not None else "solver"
            elif art is not None and not str(d.get("provenance", "")).startswith("solver"):
                errs.append(f"{path}: a value taken from a solver artefact must have provenance 'solver' "
                            f"(got {d.get('provenance')!r})")
    prov = d.get("provenance")
    if prov is None:
        errs.append(f"{path}: leaf has no provenance (a number without a provenance word is a bug)")
        prov = "assumed"
    alts = {}
    for name, a in (d.get("alternatives") or {}).items():
        if isinstance(a, dict) and ("value" in a or "from" in a):
            bad = set(a) - pconfig._ALTERNATIVE_FIELDS
            if bad:
                errs.append(f"{path}: alternative {name!r} has unknown fields {sorted(bad)}")
            alts[str(name)] = dict(a)
        else:
            alts[str(name)] = {"value": a, "_bare": True}
    if alts and "default" not in alts:
        alts["default"] = {"value": val, "provenance": prov, "generation": d.get("generation"),
                           "source": d.get("source"), "_resolved_artefact": art}
    rng = d.get("range")
    leaf = pconfig.Leaf(path=path, value=val, provenance=prov, generation=d.get("generation"), source=d.get("source"),
                        range=tuple(rng) if isinstance(rng, (list, tuple)) else rng, alternatives=alts,
                        note=d.get("note"), textbook=d.get("textbook"), disagrees=d.get("disagrees"),
                        targets=d.get("targets"), residual=d.get("residual"), identifiable=d.get("identifiable"),
                        origin=list(origin), artefact=art)
    if fell_back:
        leaf.selected_alt = FALLBACK
        leaf.origin.append(f"artefact {spec!r} missing: alternative {FALLBACK!r}")
    return leaf


#: the loader's own _make_leaf, captured before any test installs the adapter (drift guard below)
_ORIG_MAKE_LEAF = pconfig._make_leaf


def loader_has_fallback() -> bool:
    """True when mrm.params.config implements the fallback itself (then no adapter is installed)."""
    return getattr(pconfig, "ARTEFACT_FALLBACK_ALT", None) == FALLBACK


@contextlib.contextmanager
def artefact_fallback():
    """Install :func:`patched_make_leaf` unless the loader already falls back (restores the original on exit)."""
    if loader_has_fallback():
        yield False
        return
    orig = pconfig._make_leaf
    pconfig._make_leaf = patched_make_leaf
    try:
        yield True
    finally:
        pconfig._make_leaf = orig


@pytest.fixture(autouse=True)
def fallback_loader():
    """Every test runs with the artefact fallback (the adapter only when the loader lacks it); yields "installed"."""
    with artefact_fallback() as installed:
        yield installed

# -------------------------------------------------------------------------------------------------- adapter drift guard

def _mini_with_n_g(spec: str) -> dict:
    """tests/data/mini.yaml with ring.optics.n_g read from artefact ``spec`` (and a fallback alternative of 4.0)."""
    raw = pconfig._io_read_device_document(ROOT / "tests" / "data" / "mini.yaml")      # the loader's YAML (1.0e6 is a float)
    raw["ring"]["optics"]["n_g"] = {
        "value": {"from": spec}, "provenance": "solver(assumed-geometry)", "generation": "none", "source": "R01",
        "range": [3.8, 4.4],
        "alternatives": {FALLBACK: {"value": 4.0, "provenance": "inferred", "generation": "none", "source": "R01"}}}
    return raw


@pytest.mark.skipif(loader_has_fallback(), reason="the loader falls back itself; no adapter is installed")
def test_adapter_equals_the_loader_except_for_the_fallback():
    """The test-local adapter is a copy of config._make_leaf plus the artefact fallback. It must
    give the same Config as the real loader whenever no artefact is missing, and the fallback only for a missing
    artefact file, so the preset tests cannot pass on stale loader logic."""
    present = _mini_with_n_g("extracted/modes_strip400x200.json:n_g")
    missing = _mini_with_n_g("extracted/modes_does_not_exist.json:n_g")

    def raw_load(d):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pconfig.load(d)
    try:
        pconfig._make_leaf = _ORIG_MAKE_LEAF
        a = raw_load(present)
        with pytest.raises(pconfig.ConfigError):
            raw_load(missing)
        pconfig._make_leaf = patched_make_leaf
        b = raw_load(present)
        c = raw_load(missing)
    finally:
        pconfig._make_leaf = patched_make_leaf
    assert a.hash() == b.hash()
    assert {p: lf.value for p, lf in a.leaves.items()} == {p: lf.value for p, lf in b.leaves.items()}
    lf = c.leaves["ring.optics.n_g"]
    assert lf.value == 4.0 and lf.selected_alt == FALLBACK and lf.provenance == "inferred"
    assert any("modes_does_not_exist" in w for w in c.warnings)


@pytest.mark.skipif(loader_has_fallback(),
                    reason="the loader falls back itself: tests/verification/test_params_cli.py checks the file")
def test_parameters_md_is_current_under_the_fallback():
    """Staleness check of docs/PARAMETERS.md for a loader without the fallback: the committed file must equal
    `mrm params table g26` as the fallback adapter renders it (so the doc is never silently stale)."""
    from mrm.params.table import table
    doc = ROOT / "docs" / "PARAMETERS.md"
    assert doc.read_text() == table(load("g26")), "regenerate: mrm params table g26 --out docs/PARAMETERS.md"
```
