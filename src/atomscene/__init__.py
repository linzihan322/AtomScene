"""Declarative rendering of atomic structures."""

from pathlib import Path

from ase import Atoms

from .config import ConfigError, RenderConfig
from .scene import EvaluationError, Evaluator, Scene
from .structure import StructureReadError, read_structure

__all__ = [
    "ConfigError",
    "EvaluationError",
    "Evaluator",
    "RenderConfig",
    "Scene",
    "StructureReadError",
    "read_structure",
    "render",
]


def render(
    atoms: Atoms, *, output: str | Path, config: RenderConfig | None = None
) -> Path:
    """Render an atomic structure off-screen.

    Args:
        atoms: Structure to render.
        output: Image path with a PNG, JPEG, TIFF, WebP, or BMP extension.
        config: Scene configuration. Defaults to the `default` template.

    Returns:
        Path to the saved image.
    """
    from .renderer import Renderer

    if config is None:
        config = RenderConfig()
        config.use("default")
    scene = Evaluator().evaluate(atoms, config)
    return Renderer().render(scene, output)
