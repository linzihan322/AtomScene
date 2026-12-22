"""Command-line rendering of structure files."""

from pathlib import Path
from typing import Annotated

import typer

from . import RenderConfig, StructureReadError, read_structure, render

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Render atomic structures."""


@app.command("render")
def render_structure(
    structure: Annotated[Path, typer.Argument(dir_okay=False)],
    config: Annotated[
        Path | None, typer.Option("--config", "-c", dir_okay=False)
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", dir_okay=False)
    ] = None,
) -> None:
    """Render a structure. By default, save a PNG next to the input file."""
    try:
        settings = RenderConfig.load(config) if config is not None else None
    except (OSError, ValueError) as exc:
        typer.echo(f"Could not load configuration: {exc}", err=True)
        raise typer.Exit(1) from exc

    try:
        atoms = read_structure(structure)
    except StructureReadError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc

    output = output or structure.with_suffix(".png")
    try:
        destination = render(atoms, config=settings, output=output)
    except (OSError, RuntimeError, ValueError) as exc:
        typer.echo(f"Could not render {structure} to {output}: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(destination)
