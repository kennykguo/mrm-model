import subprocess

from linting import folder_readmes

SOURCE = "def physics_port_power():\n    pass\n\n\ndef helper_index():\n    pass\n"
README = "# optics\n\n| file | what it does |\n| --- | --- |\n| [ring.py](ring.py) | port power |\n\n`physics_port_power` gives $`P = \\lvert s \\rvert^2`$\n"


def check(tmp_path, readme=README, source=SOURCE):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    folder = tmp_path / "mrm" / "optics"
    folder.mkdir(parents=True, exist_ok=True)
    (tmp_path / "mrm" / "__init__.py").write_text("")
    (tmp_path / "mrm" / "README.md").write_text("# mrm\n\n[optics/](optics/README.md)\n")
    (folder / "ring.py").write_text(source)
    if readme is not None:
        (folder / "README.md").write_text(readme)
    folders = folder_readmes.package_folders(tmp_path)
    names = set().union(*(folder_readmes.defined_names(path) for f in folders for path in f.glob("*.py")))
    return [failure for f in folders for failure in folder_readmes.check_folder(f, tmp_path, names)]


def test_matching_readme_passes(tmp_path):
    assert check(tmp_path) == []


def test_missing_readme_fails(tmp_path):
    assert any("missing" in failure for failure in check(tmp_path, readme=None))


def test_unlisted_file_fails(tmp_path):
    assert any("ring.py is not listed" in failure for failure in check(tmp_path, README.replace("ring.py", "other")))


def test_undocumented_physics_function_fails(tmp_path):
    failures = check(tmp_path, source=SOURCE + "\n\ndef solver_fields():\n    pass\n")
    assert failures == ["mrm/optics/README.md: `solver_fields` is not documented. add its row and equation"]


def test_removed_function_fails(tmp_path):
    assert any("`physics_old_power` is no longer defined" in failure for failure in check(tmp_path, README + "\n`physics_old_power`\n"))


def test_broken_link_and_bare_math_fail(tmp_path):
    failures = check(tmp_path, README + "\n[gone](gone.py) and $x^2$\n")
    assert any("gone.py does not resolve" in failure for failure in failures)
    assert any("inline math" in failure for failure in failures)


def test_unlinked_subfolder_fails(tmp_path):
    assert check(tmp_path) == []
    (tmp_path / "mrm" / "README.md").write_text("# mrm\n")
    failures = folder_readmes.check_folder(tmp_path / "mrm", tmp_path, set())
    assert failures == ["mrm/README.md: subfolder optics/ is not listed. link its README"]
