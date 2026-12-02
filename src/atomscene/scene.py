from dataclasses import dataclass

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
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
    element: str
    radius: float
    draw_radius: float
    color: str
    visible: bool
    material: Material


@dataclass(slots=True)
class BondStyle:
    """An undirected bond with one-based atom indices and a diameter in Å."""

    pair: tuple[int, int]
    width: float
    color: str
    visible: bool
    material: Material


@dataclass(slots=True)
class Scene:
    """Evaluated styles and geometry in the input structure's Cartesian coordinates."""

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
    def evaluate(self, atoms: Atoms, config: RenderConfig) -> Scene:
        """Apply the last matching bonding rule and the ordered appearance rules."""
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
            _require(style, ("radius", "color"), f"atom {index + 1} ({element})")
            if style["radius"] == "covalent":
                style["radius"] = float(covalent_radii[atoms.numbers[index]])

        positions = atoms.get_positions()
        if not np.isfinite(positions).all() or not np.isfinite(atoms.cell.array).all():
            raise ValueError("atom positions and cell vectors must be finite")
        radii = np.array([style["radius"] for style in atom_styles])
        pairs = _bond_pairs(config, positions, radii, selections)
        bond_styles = _styles(
            config.bonds,
            (_pairs(rule.between, selections, *pairs.T) for rule in config.bonds),
            len(pairs),
            materials,
            {"between"},
        )
        bonds = []
        for pair, style in zip(pairs + 1, bond_styles, strict=True):
            first, second = map(int, pair)
            _require(style, ("width", "color"), f"bond {first}–{second}")
            bonds.append(BondStyle((first, second), **style))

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
            radius = style.pop("display_radius", "base")
            scale = style.pop("scale", 1)
            if radius == "bond":
                width = bond_widths[index] or isolated_width
                if width is None:
                    raise ValueError(
                        f"atom {index + 1} ({element}): no bond width for display radius"
                    )
                draw_radius = width / 2
            else:
                draw_radius = (style["radius"] if radius == "base" else radius) * scale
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


def _bond_pairs(config, positions, radii, selections):
    rules = [rule for rule in config.bonding if rule.enabled]
    if len(radii) < 2 or not any(rule.calculate for rule in rules):
        return np.empty((0, 2), dtype=int)
    maximum = max(
        rule.cutoff if rule.cutoff is not None else rule.radius_factor * 2 * radii.max()
        for rule in rules
        if rule.calculate
    )
    left, right, distances = primitive_neighbor_list(
        "ijd", [False] * 3, np.zeros((3, 3)), positions, np.nextafter(maximum, np.inf)
    )
    forward = (left < right) & (distances > 0)
    left, right, distances = left[forward], right[forward], distances[forward]
    bonded = np.zeros(len(left), dtype=bool)
    radius_sum = radii[left] + radii[right]
    for rule in rules:
        match = _pairs(rule.between, selections, left, right)
        if not rule.calculate:
            bonded[match] = False
        elif rule.cutoff is not None:
            bonded[match] = distances[match] <= rule.cutoff
        else:
            bonded[match] = distances[match] <= rule.radius_factor * radius_sum[match]
    pairs = np.column_stack((left[bonded], right[bonded]))
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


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
