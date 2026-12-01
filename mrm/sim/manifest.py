# Open a run, inspect its inputs or compare the HDF5 datasets with a repeat.
# The writer finishes trace.h5, metrics.json and report.txt before publishing manifest.json.
# Local parents and all selected corner files are saved as inputs/_extends_<i>_<name> and inputs/_corner_<i>_<name>.
# A time-compressed experiment also saves its comparison with real time in convergence.json.
from mrm.core.files import io_sha256_file
from .records.identity import CODE_ENVIRONMENT, REPO_ROOT, DATA_ROOT, io_git_identity, io_numerical_environment, io_engine_fingerprint, io_engine_input_files
from .records.artifacts import io_run_artifacts
from .records.directories import io_create_run_directory, io_runs_root, io_write_run_json, packing_json_value
from .records.reader import MANIFEST_SCHEMA, io_read_run
from .records.trace import TRACE_SCHEMA, io_read_trace, io_write_trace
from .records.comparison import validation_run_reproduction

__all__ = [
    "MANIFEST_SCHEMA", "TRACE_SCHEMA", "CODE_ENVIRONMENT", "REPO_ROOT", "DATA_ROOT", "io_git_identity", "io_numerical_environment",
    "io_engine_fingerprint", "io_engine_input_files", "io_run_artifacts", "io_sha256_file", "io_create_run_directory",
    "io_runs_root", "io_write_run_json", "packing_json_value", "io_read_run", "io_read_trace", "io_write_trace",
    "validation_run_reproduction",
]
