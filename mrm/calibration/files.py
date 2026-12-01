"""Publish a fitted device or a fit record after writing and checking the whole file."""
from __future__ import annotations

from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile
from collections.abc import Callable


# Keep the last usable fit available while a new file is being written and checked.
def io_publish_fit_file(
    path: str | Path,  # path = destination (1) - fit record or device file the reader should open - type str | Path
    text: str,  # text = contents (mixed units) - complete serialized fit record or calibrated device - type str scalar
    validate: Callable[[Path, Path], object] | None = None,  # validate = check (1) - optional check of the temporary file and its intended destination - type callable or None
) -> Path:  # return = file (1) - supplied path after the complete fit has been published - type Path
    path = Path(path)
    destination = path.resolve()
    # A sibling has the same filesystem for replacement and the same parent for relative device references.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, suffix=destination.suffix,
                            delete=True, delete_on_close=False) as stream:
        candidate = Path(stream.name)
        stream.write(text)
        stream.close()
        # A preset with valid YAML can still violate the device's units, ranges or physical relations.
        if validate is not None:
            validate(candidate, destination)
        # Keep the access mode of an existing result when replacing its contents.
        if destination.exists():
            candidate.chmod(S_IMODE(destination.stat().st_mode))
        # Replacing the file publishes it in one operation, after both serialization and validation succeeded.
        candidate.replace(destination)
    return path
