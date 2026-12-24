"""Evaluate rendering rules in the input structure's coordinate system."""

from dataclasses import dataclass
from itertools import product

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
)


class EvaluationError(ValueError):
    """Invalid structure or incomplete rendering settings.

    Attributes:
        atoms: One-based indices of affected atoms.
        bonds: Each entry is (first, second, shift) with one-based indices
            and the integer cell offset of the second atom.
        fields: Missing settings or style fields, if applicable.
    """

    def __init__(
        self,
        message: str,
        *,
        atoms: tuple[int, ...] = (),
        bonds: tuple[tuple[int, int, tuple[int, int, int]], ...] = (),
        fields: tuple[str, ...] = (),
    ):
        self.atoms = atoms
        self.bonds = bonds
        self.fields = fields
        super().__init__(message)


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
        color: Hex RGB color, or `atoms` to use each endpoint's color on its side.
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
    pbc: tuple[bool, bool, bool]
    atoms: list[AtomStyle]
    bonds: list[BondStyle]
    transform: TransformConfig
    camera: CameraConfig
    cell_style: CellConfig
    lighting: LightingConfig
    output: OutputConfig

    @property
    def center(self) -> np.ndarray:
        """Return the cell midpoint for periodic or empty structures, else the atom mean."""
        if any(self.pbc) or not len(self.positions):
            return self.cell.sum(axis=0) / 2
        return self.positions.mean(axis=0)

    def reset_view(self, *, config: RenderConfig | None = None) -> None:
        """Restore the initial view that fits every rotation.

        Args:
            config: Optional configuration to update with the new pan and zoom.
        """
        self._set_view((0.0, 0.0), 1.0, config)

    def fit_view(
        self, selector: str | None = None, *, config: RenderConfig | None = None
    ) -> None:
        """Pan and zoom to frame the target at the current rotation.

        Args:
            selector: Fit matching atoms and bonds between them. Omit to fit
                all visible geometry, including the cell outline.
            config: Optional configuration to update with the new pan and zoom.

        Raises:
            ValueError: The selector is invalid or the target has no visible geometry.
        """
        from .view import _fit_view

        translation, zoom = _fit_view(self, selector)
        self._set_view(translation, zoom, config)

    def _set_view(self, translation, zoom, config):
        self.transform.translation = translation
        self.camera.zoom = zoom
        if config is not None:
            config.transform.translation = translation
            config.camera.zoom = zoom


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
            ConfigError: Material references are invalid.
            EvaluationError: The structure is invalid or rendering settings are incomplete.
        """
        config, materials = config._compose()
        _validate_settings(config, atoms.cell.any())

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
            required = ("covalent_radius", "color", "visible", "display_radius")
            if style.get("display_radius") in ("covalent", "vdw"):
                required += ("scale",)
            if style.get("display_radius") == "vdw":
                required += ("vdw_radius",)
            _require(
                style, required, f"atom {index + 1} ({element})", atoms=(index + 1,)
            )

        positions = atoms.get_positions()
        if not np.isfinite(positions).all() or not np.isfinite(atoms.cell.array).all():
            raise EvaluationError("atom positions and cell vectors must be finite")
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
            offset = tuple(map(int, shift))
            label = f"bond {first}–{second}"
            if any(offset):
                label += f" (shift {offset})"
            _require(
                style,
                ("width", "color", "visible"),
                label,
                bonds=((first, second, offset),),
            )
            bonds.append(BondStyle((first, second), shift=offset, **style))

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
            source = style.pop("display_radius")
            scale = style.pop("scale", None)
            if source == "bond":
                width = bond_widths[index] or isolated_width
                if width is None:
                    raise EvaluationError(
                        f"atom {index + 1} ({element}): no bond width for display radius",
                        atoms=(index + 1,),
                        fields=("width",),
                    )
                draw_radius = width / 2
            else:
                draw_radius = style[f"{source}_radius"] * scale
            resolved_atoms.append(
                AtomStyle(str(element), draw_radius=draw_radius, **style)
            )

        return Scene(
            positions=positions,
            cell=atoms.cell.array.copy(),
            pbc=tuple(map(bool, atoms.pbc)),
            atoms=resolved_atoms,
            bonds=bonds,
            transform=config.transform,
            camera=config.camera,
            cell_style=config.cell,
            lighting=config.lighting,
            output=config.output,
        )


def _validate_settings(config, has_cell):
    sections = {
        "transform": config.transform,
        "camera": config.camera,
        "lighting": config.lighting,
        "output": config.output,
    }
    if has_cell:
        sections["cell"] = config.cell
    for name, light in config.lighting.lights.items():
        sections[f"lighting.lights.{name}"] = light

    missing = [
        f"{section}.{field}"
        for section, settings in sections.items()
        for field, value in settings
        if value is None and field != "pattern_length"
    ]
    if missing:
        raise EvaluationError(
            f"Missing render settings: {', '.join(missing)}. "
            'Set them explicitly or add "default" to use.',
            fields=tuple(missing),
        )


def _bond_segments(scene, bond, *, split_colors=False):
    """Keep ordinary bonds whole for framing and split periodic bonds in both views."""
    start, end = scene.positions[np.asarray(bond.pair) - 1]
    periodic = any(bond.shift)
    if not periodic and not split_colors:
        return ((start, end),)

    offset = np.asarray(bond.shift) @ scene.cell if periodic else 0
    image_end = end + offset
    midpoint = (start + image_end) / 2
    if bond.color == "atoms":
        first, second = (scene.atoms[index - 1] for index in bond.pair)
        r1, r2 = (
            atom.draw_radius if atom.visible and atom.material.opacity > 0 else 0
            for atom in (first, second)
        )
        axis = image_end - start
        length = np.linalg.norm(axis)
        if length > r1 + r2:
            midpoint += axis / length * (r1 - r2) / 2
    return (start, midpoint), (midpoint - offset, end)


def _cell_segments(scene):
    vectors = scene.cell[np.any(scene.cell != 0, axis=1)]
    if (
        not scene.cell_style.visible
        or scene.cell_style.opacity == 0
        or not len(vectors)
    ):
        return np.empty((0, 2, 3))
    corners = np.array(list(product((0, 1), repeat=len(vectors))))
    edges = np.triu(np.count_nonzero(corners[:, None] != corners, axis=2) == 1)
    return (corners @ vectors)[np.column_stack(np.nonzero(edges))]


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
            raise EvaluationError(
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
        maximum,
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
        within = distances[match] < cutoff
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
    styles = [{"material": {}} for _ in range(count)]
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


def _require(style, fields, label, *, atoms=(), bonds=()):
    missing = [field for field in fields if field not in style]
    if missing:
        raise EvaluationError(
            f"{label}: missing {', '.join(missing)}. "
            'Set the fields in a matching rule or add "default" to use.',
            atoms=atoms,
            bonds=bonds,
            fields=tuple(missing),
        )
    try:
        style["material"] = Material.model_validate(style["material"])
    except ValidationError as exc:
        fields = tuple(error["loc"][0] for error in exc.errors())
        raise EvaluationError(
            f"{label}: incomplete material ({', '.join(fields)})",
            atoms=atoms,
            bonds=bonds,
            fields=fields,
        ) from exc
