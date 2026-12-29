from linting import repository_layout as layout

GOOD = ["README.md", "pyproject.toml", "docs/README.md", "docs/learn/3-HEAT.md", "docs/pictures/ring-bank.png",
        "experiments/README.md", "experiments/nearby-heater-pi.yaml", "mrm/README.md", "mrm/plant/heat/rom.py"]


def problems(extra, **options):
    return layout.check_paths(GOOD + extra, **options)


def test_expected_places_pass():
    assert problems([]) == []


def test_file_in_the_root_is_reported():
    assert "not a root file" in problems(["notes.txt"])[0]


def test_unknown_top_level_folder_is_reported():
    assert "not a known top-level folder" in problems(["scratch/README.md"])[0]


def test_script_among_experiment_files_is_reported():
    assert "does not hold this kind of file" in problems(["experiments/helper.py"])[0]


def test_non_markdown_file_in_docs_is_reported():
    assert "does not hold this kind of file" in problems(["docs/learn/build.py"])[0]


def test_lower_case_markdown_name_is_reported():
    assert "capitals" in problems(["docs/learn/heat-notes.md"])[0]


def test_stray_and_spaced_names_are_reported():
    found = problems(["tools/run.log", "docs/pictures/ring bank.png"])
    assert any("stray working file" in line for line in found)
    assert any("space in its name" in line for line in found)


def test_missing_folder_readme_is_reported():
    assert "tools/README.md: missing" in problems(["tools/perf_bench.py"])[0]


def test_large_file_is_reported_unless_listed():
    assert "over the 5 MB limit" in problems([], sizes={"mrm/plant/heat/rom.py": 6 * 1024 * 1024})[0]
    assert problems(["docs/pictures/chip-demo.gif"], sizes={"docs/pictures/chip-demo.gif": 12 * 1024 * 1024}) == []


def test_picture_no_page_shows_is_reported():
    assert "no Markdown page shows" in problems([], shown=set())[0]
    assert problems([], shown={"docs/pictures/ring-bank.png"}) == []
