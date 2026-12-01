"""Read the content identity of a model input, measurement or recorded result."""
from __future__ import annotations

import hashlib
from pathlib import Path


# Hash the bytes of a file so numerical evidence can identify the exact input used by the model.
def io_sha256_file(
    path: str | Path,  # path = input (1) - path to the binary or text file whose bytes identify the input - type str | Path
) -> (
    str  # return = digest (1) - hexadecimal SHA-256 of the full file - type str scalar
):
    # Read in binary mode so newline translation cannot change the recorded content identity.
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
