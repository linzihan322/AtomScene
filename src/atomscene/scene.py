"""Evaluate rendering rules in the input structure's coordinate system."""

from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.neighborlist import primitive_neighbor_list
from pydantic import ValidationError

from .config import (
    CameraConfig,
    CellConfig,
    LightingConfig,
    Material,
    OutputConfig,
    RenderConfig,
    TransformConfig,
    _material_fields,
    _resolve_materials,
)


@dataclass(slots=True)
class AtomStyle:
    """Resolved appearance of an atom, with all radii in Å."""

    element: str
    covalent_radius: float
    draw_radius: float
    color: str
    visible: bool
    material: Material
    vdw_radius: float | None = None


@dataclass(slots=True)
class BondStyle:
    """Resolved appearance of a bond.

    Attributes:
        pair: One-based indices into the input structure.
        width: Cylinder diameter in Å.
        color: Hex RGB color, or `atoms` to use each endpoint's color on its half.
        visible: Whether to draw the bond.
        material: Resolved Phong material.
        shift: Integer cell offset. Add `shift @ cell` to the second atom's
            position to locate its periodic image.
    """

    pair: tuple[int, int]
    width: float
    color: str
    visible: bool
    material: Material
    shift: tuple[int, int, int] = (0, 0, 0)


@dataclass(slots=True)
class Scene:
    """Evaluated styles and geometry in input Cartesian coordinates (Å)."""

    positions: np.ndarray
    cell: np.ndarray
    atoms: list[AtomStyle]
    bonds: list[BondStyle]
    transform: TransformConfig
    camera: CameraConfig
    cell_style: CellConfig
    lighting: LightingConfig
    output: OutputConfig


class Evaluator:
    """Build scenes from structures and rendering configurations."""

    def evaluate(self, atoms: Atoms, config: RenderConfig) -> Scene:
        """Resolve bonding and appearance for a structure.

        Args:
            atoms: Structure with positions, cell, and periodic axes.
            config: Rendering declarations and template references.

        Returns:
            The evaluated scene, including hidden atoms and bonds.

        Raises:
            ValueError: The geometry or resolved configuration is invalid.
        """
        config = config.expanded()
        materials = _resolve_materials(config.materials)
        for name, light in config.lighting.lights.items():
            missing = [
                field
                for field in ("direction", "intensity", "color")
                if getattr(light, field) is None
            ]
            if missing:
                raise ValueError(f"light {name!r}: missing {', '.join(missing)}")

        elements = np.asarray(atoms.get_chemical_symbols(), dtype=str)
        selectors = {rule.selector for rule in config.atoms}
        for rule in (*config.bonding, *config.bonds):
            selectors.update(rule.between)
        selections = {
            selector: _selection(selector, elements) for selector in selectors
        }

        atom_styles = _styles(
            config.atoms,
            (selections[rule.selector] for rule in config.atoms),
            len(atoms),
            materials,
            {"selector"},
        )
        for index, (style, element) in enumerate(
            zip(atom_styles, elements, strict=True)
        ):
            required = ("covalent_radius", "color")
            if style.get("display_radius") == "vdw":
                required += ("vdw_radius",)
            _require(style, required, f"atom {index + 1} ({element})")

        positions = atoms.get_positions()
        if not np.isfinite(positions).all() or not np.isfinite(atoms.cell.array).all():
            raise ValueError("atom positions and cell vectors must be finite")
        covalent_radii = np.array([style["covalent_radius"] for style in atom_styles])
        pairs, shifts = _bond_pairs(
            config.bonding, positions, covalent_radii, selections, atoms.pbc, atoms.cell
        )
        bond_styles = _styles(
            config.bonds,
            (_pairs(rule.between, selections, *pairs.T) for rule in config.bonds),
            len(pairs),
            materials,
            {"between"},
        )
        bonds = []
        for pair, shift, style in zip(pairs + 1, shifts, bond_styles, strict=True):
            first, second = map(int, pair)
            _require(style, ("width", "color"), f"bond {first}–{second}")
            bonds.append(
                BondStyle((first, second), shift=tuple(map(int, shift)), **style)
            )

        bond_widths = np.zeros(len(atoms))
        if bonds:
            np.maximum.at(
                bond_widths, pairs, np.array([bond.width for bond in bonds])[:, None]
            )
        isolated_width = next(
            (
                rule.width
                for rule in reversed(config.bonds)
                if rule.enabled
                and rule.between == ("all", "all")
                and rule.width is not None
            ),
            None,
        )
        resolved_atoms = []
        for index, (element, style) in enumerate(
            zip(elements, atom_styles, strict=True)
        ):
            source = style.pop("display_radius", "covalent")
            scale = style.pop("scale", 1)
            if source == "bond":
                width = bond_widths[index] or isolated_width
                if width is None:
                    raise ValueError(
                        f"atom {index + 1} ({element}): no bond width for display radius"
                    )
                draw_radius = width / 2
            else:
                draw_radius = style[f"{source}_radius"] * scale
            resolved_atoms.append(
                AtomStyle(str(element), draw_radius=draw_radius, **style)
            )

        return Scene(
            positions,
            atoms.cell.array.copy(),
            resolved_atoms,
            bonds,
            config.transform,
            config.camera,
            config.cell,
            config.lighting,
            config.output,
        )


def _selection(selector: str, elements: np.ndarray) -> np.ndarray:
    if selector == "all":
        return np.ones(len(elements), dtype=bool)
    if selector.startswith("index "):
        indices = {int(number) for number in selector.split()[1:]}
        return np.array(
            [index in indices for index in range(1, len(elements) + 1)], dtype=bool
        )
    return elements == selector


def _pairs(between, selections, left, right):
    first, second = (selections[selector] for selector in between)
    return (first[left] & second[right]) | (second[left] & first[right])


def _bond_pairs(rules, positions, radii, selections, pbc, cell):
    rules = [rule for rule in rules if rule.enabled]
    for index in range(len(rules) - 1, -1, -1):
        if rules[index].between == ("all", "all"):
            rules = rules[index:]
            break
    periodic = pbc.any() and any(rule.calculate and rule.periodic for rule in rules)
    if len(radii) < (1 if periodic else 2) or not any(rule.calculate for rule in rules):
        return np.empty((0, 2), dtype=int), np.empty((0, 3), dtype=int)
    max_radius = radii.max()
    maximum = max(
        rule.cutoff if rule.cutoff is not None else rule.radius_factor * 2 * max_radius
        for rule in rules
        if rule.calculate
    )
    if periodic:
        present = np.any(cell.array != 0, axis=1)
        if (
            np.any(pbc & ~present)
            or np.linalg.matrix_rank(cell.array[present]) != present.sum()
        ):
            raise ValueError(
                "periodic bonding requires independent cell vectors and a vector for every periodic axis"
            )
        search_cell = cell.complete().array
        search_positions = positions
    else:
        search_positions = positions - positions.min(axis=0)
        search_cell = np.diag(np.maximum(search_positions.max(axis=0), 1))
    left, right, distances, shifts = primitive_neighbor_list(
        "ijdS",
        pbc if periodic else (False, False, False),
        search_cell,
        search_positions,
        np.nextafter(maximum, np.inf),
        max_nbins=len(positions),
    )
    forward = left < right
    if periodic:
        x, y, z = shifts.T
        first_nonzero = np.where(x != 0, x, np.where(y != 0, y, z))
        forward |= (left == right) & (first_nonzero > 0)
    forward &= distances > 0
    left, right, distances, shifts = (
        values[forward] for values in (left, right, distances, shifts)
    )
    bonded = np.zeros(len(left), dtype=bool)
    radius_sum = radii[left] + radii[right]
    images = shifts.any(axis=1) if periodic else None
    for rule in rules:
        match = _pairs(rule.between, selections, left, right)
        if not rule.calculate:
            bonded[match] = False
            continue
        cutoff = (
            rule.cutoff
            if rule.cutoff is not None
            else rule.radius_factor * radius_sum[match]
        )
        within = distances[match] <= cutoff
        if images is not None and not rule.periodic:
            within &= ~images[match]
        bonded[match] = within
    pairs = np.column_stack((left[bonded], right[bonded]))
    shifts = shifts[bonded]
    keys = (pairs[:, 1], pairs[:, 0])
    if periodic:
        keys = (*shifts.T[::-1], *keys)
    order = np.lexsort(keys)
    return pairs[order], shifts[order]


def _styles(rules, matches, count, materials, excluded):
    styles = [{"visible": True, "material": {}} for _ in range(count)]
    for rule, indices in zip(rules, matches, strict=True):
        if not rule.enabled:
            continue
        fields = rule.model_dump(
            exclude_none=True, exclude=excluded | {"enabled", "material"}
        )
        material = _material_fields(rule.material, materials)
        for index in np.flatnonzero(indices):
            style = styles[index]
            style.update(fields)
            style["material"] = style["material"] | material
    return styles


def _require(style, fields, label):
    missing = [field for field in fields if field not in style]
    if missing:
        raise ValueError(f"{label}: missing {', '.join(missing)}")
    try:
        style["material"] = Material.model_validate(style["material"])
    except ValidationError as exc:
        fields = ", ".join(error["loc"][0] for error in exc.errors())
        raise ValueError(f"{label}: incomplete material ({fields})") from exc
