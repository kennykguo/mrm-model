# run `python -m mrm.calibration` with the same options as `mrm calibrate`.
import sys

from mrm.calibration.cli import io_calibration_command

if __name__ == "__main__":
    sys.exit(io_calibration_command())
