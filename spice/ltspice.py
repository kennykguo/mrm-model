# run LTspice in batch mode and read the waveform file it writes.
# run_netlist simulates one netlist and returns the path of its .raw file.
# read_raw returns the saved signals as arrays keyed by lower-case name, such as "v(t_ring0)".

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

# places where LTspice is usually installed - the LTSPICE environment variable overrides them
LTSPICE_CANDIDATES = (
    "/Applications/LTspice.app/Contents/MacOS/LTspice",
    "C:/Program Files/ADI/LTspice/LTspice.exe",
    "C:/Program Files/LTC/LTspiceXVII/XVIIx64.exe",
)


# path of the LTspice program, or None when it is not installed.
def find_ltspice() -> str | None:
    override = os.environ.get("LTSPICE")
    if override:
        return override
    for candidate in LTSPICE_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return shutil.which("ltspice") or shutil.which("LTspice")


# simulate one netlist in batch mode and return the path of its .raw file.
# LTspice writes <name>.raw and <name>.log beside the netlist.
# raise RuntimeError with the end of the log when no waveform file appears.
def run_netlist(netlist: Path, timeout_s: float = 1800.0) -> Path:
    program = find_ltspice()
    if program is None:
        raise RuntimeError("LTspice not found - set the LTSPICE environment variable to its program path")
    netlist = Path(netlist).resolve()
    raw_path = netlist.with_suffix(".raw")
    raw_path.unlink(missing_ok=True)
    subprocess.run([program, "-b", netlist.name], cwd=netlist.parent, check=False, timeout=timeout_s,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not raw_path.exists():
        raise RuntimeError(f"LTspice wrote no waveform for {netlist.name}\n{read_log(netlist)[-2000:]}")
    return raw_path


# text of the log that LTspice wrote for a netlist (UTF-16 on current versions).
def read_log(netlist: Path) -> str:
    data = Path(netlist).with_suffix(".log").read_bytes()
    return data.decode("utf-16-le" if b"\x00" in data[:64] else "utf-8", errors="replace")


# read a binary LTspice .raw file.
# returns {signal name in lower case: float64 array with one value per saved point}.
# a transient file stores time as float64 and, unless the netlist sets numdgt above 6, the signals as float32.
# LTspice marks some time points with a negative sign - the magnitude is the time.
# an AC file stores every value, the frequency included, as complex128. a stepped run appends its sweeps end to end.
def read_raw(raw_path: Path) -> dict[str, np.ndarray]:
    data = Path(raw_path).read_bytes()
    utf16 = data[1:2] == b"\x00"
    encoding = "utf-16-le" if utf16 else "utf-8"
    marker = "Binary:\n".encode(encoding)
    split = data.find(marker)
    if split < 0:
        raise ValueError(f"{raw_path} is not a binary LTspice waveform file")
    header = data[:split].decode(encoding)
    body = data[split + len(marker):]
    flags = _header_value(header, "Flags").split()
    n_variables = int(_header_value(header, "No. Variables"))
    n_points = int(_header_value(header, "No. Points"))
    names = [line.split("\t")[2].lower() for line in header.split("Variables:\n")[1].splitlines() if line.strip()]
    if "complex" in flags:
        table = np.frombuffer(body, dtype="<c16", count=n_points * n_variables).reshape(n_points, n_variables)
        return {name: np.array(table[:, i]) for i, name in enumerate(names)}
    if "double" in flags:
        table = np.frombuffer(body, dtype="<f8", count=n_points * n_variables).reshape(n_points, n_variables)
        columns = [table[:, i] for i in range(n_variables)]
    else:
        point = np.dtype([("x", "<f8"), ("y", "<f4", (n_variables - 1,))])
        table = np.frombuffer(body, dtype=point, count=n_points)
        columns = [table["x"]] + [table["y"][:, i].astype(float) for i in range(n_variables - 1)]
    signals = {name: np.array(column, dtype=float) for name, column in zip(names, columns)}
    if "time" in signals:
        signals["time"] = np.abs(signals["time"])
    return signals


# value of one `Key: value` line of a waveform file header.
def _header_value(header: str, key: str) -> str:
    for line in header.splitlines():
        if line.startswith(key + ":"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"waveform header has no {key!r} line")
