"""Rendering declarations, template loading, and TOML serialization."""

from __future__ import annotations

import re
import tomllib
from collections import deque
from graphlib import CycleError, TopologicalSorter
from importlib.resources import files
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import tomlkit
from ase.data import atomic_numbers
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    StrictBool,
    StrictFloat,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    model_validator,
)

Color = Annotated[
    str, StringConstraints(pattern=r"^#[0-9a-fA-F]{6}$"), AfterValidator(str.lower)
]
Positive = Annotated[StrictFloat, Field(gt=0)]
Unit = Annotated[StrictFloat, Field(ge=0, le=1)]
Shininess = Annotated[StrictFloat, Field(ge=0, le=128)]
_INDEX = re.compile(r"index(?: +[1-9][0-9]*)+")
_TEMPLATES = files("atomscene").joinpath("templates")
_BUILTIN_TEMPLATES = (
    "default",
    "ball-and-stick",
    "ball",
    "vdw",
    "licorice",
    "jmol",
    "gaussview",
    "materials-studio",
)
_REFERENCES = TypeAdapter(tuple[Annotated[str, StringConstraints(min_length=1)], ...])


def _vector_input(value):
    return value.tolist() if isinstance(value, np.ndarray) else value


def _nonzero(vector):
    if not any(vector):
        raise ValueError("light direction must be nonzero")
    return vector


def _selector(value):
    if value == "all" or value in atomic_numbers or _INDEX.fullmatch(value):
        return value
    raise ValueError("expected an element symbol, 'all', or 'index 1 2 ...'")


Vector = Annotated[
    tuple[StrictFloat, StrictFloat, StrictFloat], BeforeValidator(_vector_input)
]
Vector2 = Annotated[tuple[StrictFloat, StrictFloat], BeforeValidator(_vector_input)]
Direction = Annotated[Vector, AfterValidator(_nonzero)]
Selector = Annotated[str, AfterValidator(_selector)]
Projection = Annotated[
    Literal["orthographic", "o", "perspective", "p"],
    AfterValidator(
        lambda value: {"o": "orthographic", "p": "perspective"}.get(value, value)
    ),
]


_Source = str | Path | None
_Chain = tuple[tuple[_Source, int], ...]


class ConfigError(ValueError):
    """Invalid configuration or template reference.

    Attributes:
        source: File path, built-in name, or None for an in-memory root.
        field: First failing field path with zero-based indices, empty for document errors.
        chain: Parent sources and their zero-based use indices, from the root.
    """

    def __init__(
        self,
        message: str,
        *,
        source: _Source = None,
        field: tuple[str | int, ...] = (),
        chain: _Chain = (),
    ):
        self.source = source
        self.field = field
        self.chain = chain
        location = "".join(
            f"{parent or 'RenderConfig'} use[{index}] → " for parent, index in chain
        )
        location += str(source or "RenderConfig")
        if field:
            location += " / " + ".".join(map(str, field))
        super().__init__(f"{location}: {message}")


class _Config(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, validate_assignment=True
    )


class Material(_Config):
    """Resolved Phong coefficients and surface opacity."""

    model_config = ConfigDict(frozen=True)

    ambient: Unit
    diffuse: Unit
    specular: Unit
    shininess: Shininess
    opacity: Unit


class MaterialConfig(_Config):
    """Partial Phong settings with optional inheritance from a named material."""

    base: str | None = None
    ambient: Unit | None = None
    diffuse: Unit | None = None
    specular: Unit | None = None
    shininess: Shininess | None = None
    opacity: Unit | None = None


class AtomConfig(_Config):
    """Appearance overrides for atoms matched by a selector.

    Attributes:
        selector: Element symbol, `all`, or `index` followed by one-based indices.
        enabled: Whether to apply this rule.
        visible: Whether to draw the matching spheres.
        color: Hex RGB color for the spheres.
        covalent_radius: Radius in Å used to determine bonds.
        vdw_radius: Van der Waals radius in Å.
        display_radius: Radius source. In `bond` mode, the sphere diameter equals
            the widest attached bond's diameter, or the general bond width for
            an isolated atom.
        scale: Sphere radius multiplier for `covalent` and `vdw` modes.
        material: Named material or inline Phong overrides.
    """

    selector: Selector
    enabled: StrictBool = True
    visible: StrictBool | None = None
    color: Color | None = None
    covalent_radius: Positive | None = None
    vdw_radius: Positive | None = None
    display_radius: Literal["covalent", "vdw", "bond"] | None = None
    scale: Positive | None = None
    material: str | MaterialConfig | None = None


class BondingConfig(_Config):
    """Distance rule for an unordered pair of atom selectors.

    The last enabled matching rule applies. The distance must be strictly
    less than the absolute or radius-based threshold.

    Attributes:
        between: Atom selectors for the two endpoints.
        enabled: Whether this rule participates in matching.
        calculate: Set to false to exclude matching pairs. If true, specify
            exactly one of `cutoff` and `radius_factor`.
        periodic: Whether to consider images along the structure's periodic axes.
        cutoff: Absolute distance threshold in Å.
        radius_factor: Multiplier for the sum of the two covalent radii.
    """

    between: tuple[Selector, Selector]
    enabled: StrictBool = True
    calculate: StrictBool = True
    periodic: StrictBool = True
    cutoff: Positive | None = None
    radius_factor: Positive | None = None

    @model_validator(mode="after")
    def check_distance(self):
        """Require one distance threshold for rules that calculate bonds."""
        thresholds = sum(
            value is not None for value in (self.cutoff, self.radius_factor)
        )
        if thresholds > 1 or (self.calculate and not thresholds):
            raise ValueError(
                "set exactly one of cutoff or radius_factor to calculate bonds"
            )
        return self


class BondConfig(_Config):
    """Appearance overrides for bonds matched by their endpoints.

    Attributes:
        between: Unordered pair of selectors for the bond endpoints.
        enabled: Whether to apply this rule.
        visible: Whether to draw matching bonds.
        color: Hex RGB color, or `atoms` to use each endpoint's color on its side.
        width: Cylinder diameter in Å.
        material: Named material or inline Phong overrides.
    """

    between: tuple[Selector, Selector]
    enabled: StrictBool = True
    visible: StrictBool | None = None
    color: Color | Literal["atoms"] | None = None
    width: Positive | None = None
    material: str | MaterialConfig | None = None


class TransformConfig(_Config):
    """Recenter the structure, rotate it, then pan in the view plane.

    Attributes:
        rotation: Angles in degrees about fixed X, Y, and Z axes, in that order.
        translation: World XY displacement in Å applied after rotation.
    """

    rotation: Vector | None = None
    translation: Vector2 | None = None


class CameraConfig(_Config):
    """Camera looking along world −Z with +Y up.

    Attributes:
        projection: Orthographic (`o`) or perspective (`p`) projection.
        zoom: Magnification relative to the initial view.
    """

    projection: Projection | None = None
    zoom: Positive | None = None


class CellConfig(_Config):
    """Drawing settings for the unit cell edges.

    Attributes:
        visible: Whether to draw the edges.
        color: Hex RGB color for the edges.
        line_width: Stroke width in pixels.
        line_style: Stroke pattern.
        pattern_length: Length of one pattern repeat in Å. Defaults to one
            twelfth of the longest edge.
        opacity: Edge opacity from 0 to 1.
    """

    visible: StrictBool | None = None
    color: Color | None = None
    line_width: Positive | None = None
    line_style: Literal["solid", "dashed", "dotted", "dash-dot"] | None = None
    pattern_length: Positive | None = None
    opacity: Unit | None = None


class LightConfig(_Config):
    """Settings for one directional light.

    Attributes:
        direction: Direction the light rays travel in world coordinates.
        intensity: Nonnegative light intensity.
        color: Hex RGB light color.
        enabled: Whether the light illuminates the scene.
        shadow: Whether objects can block light and cast shadows.
    """

    direction: Direction | None = None
    intensity: Annotated[StrictFloat, Field(ge=0)] | None = None
    color: Color | None = None
    enabled: StrictBool = True
    shadow: StrictBool = False


class LightingConfig(_Config):
    """Named directional lights and scene-wide ambient occlusion."""

    ambient_occlusion: StrictBool | None = None
    lights: dict[str, LightConfig] = Field(default_factory=dict)


class OutputConfig(_Config):
    """Settings for the exported image.

    Attributes:
        width: Image width in pixels.
        height: Image height in pixels.
        background: Hex RGB color for an opaque background.
        transparent: Use a transparent background in PNG, TIFF, and WebP.
        antialiasing: Edge smoothing method.
    """

    width: Annotated[int, Field(gt=0, strict=True)] | None = None
    height: Annotated[int, Field(gt=0, strict=True)] | None = None
    background: Color | None = None
    transparent: StrictBool | None = None
    antialiasing: Literal["none", "fxaa", "ssaa"] | None = None


class RenderConfig(_Config):
    """Editable local declarations and their loaded rendering templates."""

    atoms: list[AtomConfig] = Field(default_factory=list)
    bonding: list[BondingConfig] = Field(default_factory=list)
    bonds: list[BondConfig] = Field(default_factory=list)
    materials: dict[str, MaterialConfig] = Field(default_factory=dict)
    transform: TransformConfig = Field(default_factory=TransformConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    cell: CellConfig = Field(default_factory=CellConfig)
    lighting: LightingConfig = Field(default_factory=LightingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    _source: _Source = PrivateAttr(default=None)
    _chain: _Chain = PrivateAttr(default=())
    _reference_directory: Path | None = PrivateAttr(default=None)
    _references: tuple[str, ...] = PrivateAttr(default=())
    _uses: tuple[RenderConfig, ...] = PrivateAttr(default=())

    @property
    def uses(self) -> list[str]:
        """Return a copy of the original top-level references in declaration order."""
        return list(self._references)

    @staticmethod
    def builtin_templates() -> tuple[str, ...]:
        """Return the built-in names in default, drawing style, and palette order."""
        return _BUILTIN_TEMPLATES

    @classmethod
    def load(cls, source: str | Path) -> RenderConfig:
        """Load a TOML document and validate its template stack.

        Args:
            source: TOML path. Each relative reference resolves beside the
                document that declares it.

        Returns:
            The configuration with its local declarations and template links.

        Raises:
            ConfigError: The document or a referenced template is invalid.
        """
        source = Path(source)
        try:
            source = source.expanduser().resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ConfigError(str(exc), source=source) from exc
        config, references = cls._read_document(source)
        config._reference_directory = source.parent
        config._load_templates(references)
        return config

    def use(self, *references: str) -> None:
        """Replace the template list and load it immediately.

        Args:
            *references: Built-in names or paths in application order. Omit
                all references to clear the list. Relative paths resolve from
                the loaded file's directory or the configuration's initial
                template working directory in Python.

        Raises:
            ConfigError: A declaration or reference is invalid. The previous
                template list remains active.
        """
        self._load_templates(self._validate_references(references, self._source, ()))

    def refresh_templates(self) -> None:
        """Reload the current templates while keeping local declarations.

        Raises:
            ConfigError: A declaration or reference is invalid. The previous
                templates remain active.
        """
        self._load_templates(self._references)

    def save(self, destination: str | Path, *, flatten: StrictBool = False) -> Path:
        """Save the rendering configuration to TOML.

        Args:
            destination: Output TOML path.
            flatten: Merge template declarations into the saved configuration.

        Returns:
            Path to the saved TOML file.
        """
        destination = Path(destination).expanduser()
        config = self
        references = self.uses
        if flatten:
            config, _ = self._compose()
            references = []
        data = {"use": references}
        data.update(
            (key, value) for key, value in config._declarations().items() if value
        )
        destination.write_text(tomlkit.dumps(data), encoding="utf-8")
        return destination

    @staticmethod
    def _validate_references(values, source, chain):
        try:
            return _REFERENCES.validate_python(values)
        except ValidationError as exc:
            raise ConfigError(
                str(exc),
                source=source,
                chain=chain,
                field=("use", *exc.errors()[0]["loc"]),
            ) from exc

    @classmethod
    def _read_document(
        cls, source: str | Path, chain: _Chain = ()
    ) -> tuple[RenderConfig, tuple[str, ...]]:
        file = (
            source
            if isinstance(source, Path)
            else _TEMPLATES.joinpath(f"{source}.toml")
        )
        try:
            with file.open("rb") as stream:
                data = tomllib.load(stream)
        except (OSError, ValueError) as exc:
            raise ConfigError(str(exc), source=source, chain=chain) from exc
        references = cls._validate_references(data.pop("use", []), source, chain)
        try:
            config = cls.model_validate(data)
        except ValidationError as exc:
            raise ConfigError(
                str(exc), source=source, chain=chain, field=exc.errors()[0]["loc"]
            ) from exc
        config._source = source
        config._chain = chain
        return config, references

    def _load_templates(self, references: tuple[str, ...]) -> None:
        directory = self._reference_directory or Path.cwd()
        pending = deque([(self, directory, references)])
        loaded: dict[str | Path, RenderConfig] = {}
        graph: dict[str | Path | None, dict[str | Path, int]] = {}

        while pending:
            document, base, dependencies = pending.popleft()
            referrer = document._source
            edges = graph[referrer] = {}
            for index in range(len(dependencies) - 1, -1, -1):
                reference = dependencies[index]
                if reference in _BUILTIN_TEMPLATES:
                    key = reference
                    template_directory = base
                else:
                    try:
                        key = (base / Path(reference).expanduser()).resolve()
                    except (OSError, RuntimeError, ValueError) as exc:
                        raise ConfigError(
                            f"{reference!r}: {exc}",
                            source=referrer,
                            chain=document._chain,
                            field=("use", index),
                        ) from exc
                    template_directory = key.parent
                edges.setdefault(key, index)
                if key == self._source or key in loaded:
                    continue
                chain = (*document._chain, (referrer, index))
                config, children = self._read_document(key, chain)
                loaded[key] = config
                if children:
                    pending.append((config, template_directory, children))

        try:
            TopologicalSorter(graph).prepare()
        except CycleError as exc:
            cycle = list(reversed(exc.args[1]))
            first = cycle[0]
            origin = self if first == self._source else loaded[first]
            chain = list(origin._chain)
            for parent, child in pairwise(cycle):
                chain.append((parent, graph[parent][child]))
            raise ConfigError(
                "template cycle", source=first, chain=tuple(chain)
            ) from exc

        templates = tuple(reversed(loaded.values()))
        self._compose(templates)
        self._reference_directory = directory
        self._references = references
        self._uses = templates

    def _declarations(self) -> dict:
        def fields(model):
            return model.model_dump(mode="json", exclude_unset=True, exclude_none=True)

        lighting = fields(self.lighting)
        if self.lighting.lights:
            lighting["lights"] = {
                name: fields(light) for name, light in self.lighting.lights.items()
            }
        return {
            "atoms": [fields(rule) for rule in self.atoms],
            "bonding": [fields(rule) for rule in self.bonding],
            "bonds": [fields(rule) for rule in self.bonds],
            "materials": {
                name: fields(material) for name, material in self.materials.items()
            },
            "transform": fields(self.transform),
            "camera": fields(self.camera),
            "cell": fields(self.cell),
            "lighting": lighting,
            "output": fields(self.output),
        }

    def _compose(
        self,
        templates: tuple[RenderConfig, ...] | None = None,
    ) -> tuple[RenderConfig, dict[str, dict]]:
        if templates is None:
            templates = self._uses
        documents = (*templates, self)
        merged = {"atoms": [], "bonding": [], "bonds": []}
        base_origins = {}
        for document in documents:
            data = document._declarations()
            for section in ("atoms", "bonding", "bonds"):
                merged[section].extend(data.pop(section))
            for name, fields in data["materials"].items():
                if "base" in fields:
                    base_origins[name] = document
            _overlay(merged, data)

        config = RenderConfig.model_validate(merged)
        materials = _resolve_materials(config.materials, base_origins)
        for document in documents:
            for section, rules in (
                ("atoms", document.atoms),
                ("bonds", document.bonds),
            ):
                for index, rule in enumerate(rules):
                    value = rule.material
                    inline = isinstance(value, MaterialConfig)
                    name = value.base if inline else value
                    if name is not None and name not in materials:
                        field = (section, index, "material")
                        if inline:
                            field += ("base",)
                        raise ConfigError(
                            f"unknown material: {name!r}",
                            source=document._source,
                            chain=document._chain,
                            field=field,
                        )
        return config, materials


def _overlay(target: dict, declarations: dict) -> None:
    for key, value in declarations.items():
        if isinstance(value, dict):
            _overlay(target.setdefault(key, {}), value)
        else:
            target[key] = value


def _material_fields(
    value: str | MaterialConfig | None, materials: dict[str, dict]
) -> dict:
    if value is None:
        return {}
    if isinstance(value, str):
        return materials[value]
    inherited = materials[value.base] if value.base is not None else {}
    return inherited | value.model_dump(exclude_none=True, exclude={"base"})


def _resolve_materials(
    definitions: dict[str, MaterialConfig], origins: dict[str, RenderConfig]
) -> dict[str, dict]:
    resolved: dict[str, dict] = {}

    def resolve(name: str, chain: list[str]) -> None:
        if name in resolved:
            return
        definition = definitions[name]
        base = definition.base
        if base is not None:
            if base not in definitions or base in chain or base == name:
                origin = origins[name]
                message = (
                    f"unknown material: {base!r}"
                    if base not in definitions
                    else f"material cycle: {' → '.join([*chain, name, base])}"
                )
                raise ConfigError(
                    message,
                    source=origin._source,
                    chain=origin._chain,
                    field=("materials", name, "base"),
                )
            resolve(base, [*chain, name])
        resolved[name] = _material_fields(definition, resolved)

    for name in definitions:
        resolve(name, [])
    return resolved
