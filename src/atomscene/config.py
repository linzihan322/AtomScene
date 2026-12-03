"""Rendering declarations, template loading, and TOML serialization."""

import os
import re
import tomllib
from importlib.resources import files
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
Direction = Annotated[Vector, AfterValidator(_nonzero)]
Selector = Annotated[str, AfterValidator(_selector)]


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

    The last enabled matching rule determines whether and how a pair bonds.

    Attributes:
        between: Atom selectors for the two endpoints.
        enabled: Whether this rule participates in matching.
        calculate: Set to false to exclude matching pairs. If true, specify
            exactly one of `cutoff` and `radius_factor`.
        periodic: Whether to consider images along the structure's periodic axes.
        cutoff: Maximum bond length in Å.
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
        color: Hex RGB color, or `atoms` to use each endpoint's color on its half.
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
    """Rigid transform applied before framing the structure.

    Attributes:
        rotation: Angles in degrees about fixed X, Y, and Z axes, in that order.
        center: Rotation center in Å. Omit it to use the mean atom position
            or the cell center for an empty structure.
        translation: Displacement in Å applied after rotation.
    """

    rotation: Vector = (0, 0, 0)
    center: Vector | None = None
    translation: Vector = (0, 0, 0)


class CameraConfig(_Config):
    """Camera looking along world −Z with +Y up.

    Attributes:
        projection: Projection mode. Defaults to orthographic.
        target: World-space focal point in Å. Defaults to automatic framing.
        parallel_scale: Half the orthographic viewport height in Å before zoom.
        zoom: Zoom factor applied after framing.
    """

    projection: Literal["orthographic", "perspective"] = "orthographic"
    target: Vector | None = None
    parallel_scale: Positive | None = None
    zoom: Positive = 1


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

    visible: StrictBool = False
    color: Color = "#555555"
    line_width: Positive = 1.5
    line_style: Literal["solid", "dashed", "dotted", "dash-dot"] = "solid"
    pattern_length: Positive | None = None
    opacity: Unit = 1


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

    ambient_occlusion: StrictBool = False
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

    width: Annotated[int, Field(gt=0, strict=True)] = 1200
    height: Annotated[int, Field(gt=0, strict=True)] = 900
    background: Color = "#ffffff"
    transparent: StrictBool = False
    antialiasing: Literal["none", "fxaa", "ssaa"] = "fxaa"


class RenderConfig(_Config):
    """Scene declarations shared by Python and TOML."""

    use: list[str]
    atoms: list[AtomConfig] = Field(default_factory=list)
    bonding: list[BondingConfig] = Field(default_factory=list)
    bonds: list[BondConfig] = Field(default_factory=list)
    materials: dict[str, MaterialConfig] = Field(default_factory=dict)
    transform: TransformConfig = Field(default_factory=TransformConfig)
    camera: CameraConfig = Field(default_factory=CameraConfig)
    cell: CellConfig = Field(default_factory=CellConfig)
    lighting: LightingConfig = Field(default_factory=LightingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    _source: Path | None = PrivateAttr(default=None)

    @staticmethod
    def builtin_templates() -> tuple[str, ...]:
        """Return the built-in names in default, drawing style, and palette order."""
        return _BUILTIN_TEMPLATES

    @classmethod
    def load(cls, source: str | Path) -> "RenderConfig":
        """Load and validate TOML declarations before template expansion.

        Args:
            source: TOML path. Relative template paths resolve beside this file.

        Returns:
            The declared configuration. Use `expanded()` to resolve templates.
        """
        source = Path(source).expanduser().resolve()
        with source.open("rb") as stream:
            config = cls.model_validate(tomllib.load(stream))
        config._source = source
        return config

    def save(self, destination: str | Path, *, flatten: StrictBool = False) -> Path:
        """Save the rendering configuration to TOML.

        Args:
            destination: Output TOML path.
            flatten: Merge template declarations into the saved configuration.

        Returns:
            Path to the saved TOML file.
        """
        destination = Path(destination).expanduser()
        config = self.expanded() if flatten else self
        data = config._declarations()
        directory = self._source.parent if self._source else Path.cwd()
        data["use"] = [
            os.path.relpath(directory / ref, destination.resolve().parent)
            if _external(ref) and not Path(ref).expanduser().is_absolute()
            else ref
            for ref in config.use
        ]
        ordered = {"use": data.pop("use")}
        ordered.update((key, value) for key, value in data.items() if value)
        destination.write_text(tomlkit.dumps(ordered), encoding="utf-8")
        return destination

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

    def expanded(self) -> "RenderConfig":
        """Return a new configuration with templates applied in order.

        Validate material references against the merged definitions.
        The result has an empty `use` list.
        """
        merged = {}
        _expand(self, merged, [str(self._source)] if self._source else [])
        config = RenderConfig.model_validate(merged | {"use": []})
        materials = _resolve_materials(config.materials)
        for rule in (*config.atoms, *config.bonds):
            _material_fields(rule.material, materials)
        return config


def _external(reference: str) -> bool:
    return Path(reference).suffix.lower() == ".toml" or "/" in reference


def _expand(config: RenderConfig, merged: dict, chain: list[str]) -> None:
    for ref in config.use:
        if _external(ref):
            directory = config._source.parent if config._source else Path.cwd()
            source = (directory / Path(ref).expanduser()).resolve()
            name = str(source)
        else:
            if ref not in _BUILTIN_TEMPLATES:
                raise ValueError(f"unknown template: {ref}")
            source = _TEMPLATES.joinpath(f"{ref}.toml")
            name = ref
        if name in chain:
            raise ValueError(f"template cycle: {' → '.join([*chain, name])}")
        try:
            template = (
                RenderConfig.load(source)
                if _external(ref)
                else RenderConfig.model_validate(
                    tomllib.loads(source.read_text(encoding="utf-8"))
                )
            )
        except FileNotFoundError as exc:
            raise ValueError(f"unknown template: {name}") from exc
        _expand(template, merged, [*chain, name])

    declarations = config._declarations()
    for key in ("atoms", "bonding", "bonds"):
        if key in declarations:
            merged.setdefault(key, []).extend(declarations.pop(key))
    _overlay(merged, declarations)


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
    name = value if isinstance(value, str) else value.base
    if name is not None and name not in materials:
        raise ValueError(f"unknown material: {name!r}")
    inherited = materials[name] if name is not None else {}
    if isinstance(value, str):
        return inherited
    return inherited | value.model_dump(exclude_none=True, exclude={"base"})


def _resolve_materials(definitions: dict[str, MaterialConfig]) -> dict[str, dict]:
    resolved: dict[str, dict] = {}

    def resolve(name: str, chain: list[str]) -> None:
        if name in resolved:
            return
        if name in chain:
            raise ValueError(f"material cycle: {' → '.join([*chain, name])}")
        if name not in definitions:
            raise ValueError(f"unknown material: {name!r}")
        definition = definitions[name]
        if definition.base is not None:
            resolve(definition.base, [*chain, name])
        resolved[name] = _material_fields(definition, resolved)

    for name in definitions:
        resolve(name, [])
    return resolved
