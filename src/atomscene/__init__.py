"""Declarative rendering of atomic structures."""

from pathlib import Path

from ase import Atoms

from .config import RenderConfig
from .scene import Evaluator, Scene

__all__ = ["Evaluator", "RenderConfig", "Scene", "render"]


def render(
    atoms: Atoms, *, output: str | Path, config: RenderConfig | None = None
) -> Path:
    """Render an ASE structure with the default template or a supplied configuration."""
    from .renderer import Renderer

    scene = Evaluator().evaluate(
        atoms, config if config is not None else RenderConfig(use=["default"])
    )
    return Renderer().render(scene, output)
