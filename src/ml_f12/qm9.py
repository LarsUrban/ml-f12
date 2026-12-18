"""Read QM9 geometries and write them as standard XYZ files.

QM9 source: Ramakrishnan et al., Sci. Data 1, 140022 (2014).
Coordinates are in Angstrom.
"""

from dataclasses import dataclass
from pathlib import Path

QM9_ELEMENTS = {"H", "C", "N", "O", "F"}


@dataclass
class Geometry:
    """One molecule: element symbols and coordinates (Angstrom).

    Coordinates are kept as the original strings so no digits are lost.
    """

    index: int
    elements: list[str]
    coords: list[tuple[str, str, str]]


def qm9_number(value: str) -> str:
    """Convert a QM9 number string to a plain float string.

    Some QM9 numbers use Mathematica notation (``1.2*^-5`` for ``1.2e-5``).
    Raises ValueError if the string is not a number.
    """
    value = value.replace("*^", "e")
    float(value)  # only for validation
    return value


def read_uncharacterized(path: Path) -> set[int]:
    """Return the QM9 indices listed in ``uncharacterized.txt``.

    Only lines whose first field is an integer are data lines.
    """
    indices: set[int] = set()
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields and fields[0].isdigit():
            indices.add(int(fields[0]))
    return indices


def read_qm9_xyz(path: Path) -> Geometry:
    """Read one QM9 ``dsgdb9nsd_XXXXXX.xyz`` file.

    Raises ValueError if the file does not have the expected structure.
    """
    lines = path.read_text().splitlines()
    n_atoms = int(lines[0])

    header = lines[1].split()
    if len(header) < 2 or header[0] != "gdb":
        raise ValueError(f"unexpected property line: {lines[1][:40]!r}")
    index = int(header[1])

    expected_index = int(path.stem.split("_")[1])
    if index != expected_index:
        raise ValueError(f"index {index} in file does not match file name")

    # After the atoms: frequencies, SMILES and InChI lines.
    if len(lines) != n_atoms + 5:
        raise ValueError(f"{len(lines)} lines, expected {n_atoms + 5}")

    elements: list[str] = []
    coords: list[tuple[str, str, str]] = []
    for line in lines[2 : 2 + n_atoms]:
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"atom line has {len(fields)} fields: {line!r}")
        element = fields[0]
        if element not in QM9_ELEMENTS:
            raise ValueError(f"unexpected element {element!r}")
        x, y, z = (qm9_number(f) for f in fields[1:4])
        elements.append(element)
        coords.append((x, y, z))

    return Geometry(index=index, elements=elements, coords=coords)


def write_xyz(geometry: Geometry, path: Path) -> None:
    """Write a geometry as standard XYZ (Angstrom) with an empty comment line."""
    lines = [str(len(geometry.elements)), ""]
    for element, (x, y, z) in zip(geometry.elements, geometry.coords, strict=True):
        lines.append(f"{element:<2} {x:>15} {y:>15} {z:>15}")
    path.write_text("\n".join(lines) + "\n")
