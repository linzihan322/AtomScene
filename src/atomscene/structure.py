"""Read atomic structures with ASE."""

from pathlib import Path

from ase import Atoms
from ase.io import ParseError, read
from ase.io.formats import UnknownFileTypeError


class StructureReadError(ValueError):
    """Failure to read a structure file.

    Attributes:
        source: Input file path. The original exception is available as __cause__.
    """

    def __init__(self, source: Path, detail: str):
        self.source = source
        super().__init__(f"Could not read structure {source}: {detail}")


def read_structure(source: str | Path) -> Atoms:
    """Read the last frame of a structure file.

    Args:
        source: File path. An @ in the filename is treated literally.

    Returns:
        The last frame as an ASE Atoms object.

    Raises:
        StructureReadError: The file could not be read or has no valid frames.
    """
    source = Path(source)
    try:
        return read(source, index=-1, do_not_split_by_at_sign=True)
    except (
        IndexError,
        KeyError,
        OSError,
        ParseError,
        RuntimeError,
        StopIteration,
        UnknownFileTypeError,
        ValueError,
    ) as exc:
        if isinstance(exc, StopIteration):
            detail = "no valid frames found"
        elif isinstance(exc, UnknownFileTypeError):
            detail = f"unrecognized file format ({exc})"
        else:
            detail = str(exc)
        raise StructureReadError(source, detail) from exc
