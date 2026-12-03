"""Declarative rendering of atomic structures."""

from pathlib import Path

from ase import Atoms

from .config import RenderConfig
from .scene import Evaluator, Scene

__all__ = ["Evaluator", "RenderConfig", "Scene", "render"]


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

    scene = Evaluator().evaluate(
        atoms, config if config is not None else RenderConfig(use=["default"])
    )
    return Renderer().render(scene, output)
