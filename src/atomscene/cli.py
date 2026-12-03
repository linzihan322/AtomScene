"""Command-line rendering of structure files."""

from pathlib import Path
from typing import Annotated

import typer
from ase.io import ParseError, read
from ase.io.formats import UnknownFileTypeError

from . import RenderConfig, render

app = typer.Typer(no_args_is_help=True)


@app.callback()
def main() -> None:
    """Render atomic structures."""


@app.command("render")
def render_structure(
    structure: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, readable=True)
    ],
    config: Annotated[
        Path | None, typer.Option("--config", "-c", exists=True, dir_okay=False)
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", dir_okay=False)
    ] = None,
) -> None:
    """Render a structure. By default, save a PNG next to the input file."""
    try:
        settings = RenderConfig.load(config) if config is not None else None
        atoms = read(structure, index=-1)
        destination = render(
            atoms, config=settings, output=output or structure.with_suffix(".png")
        )
    except (
        ValueError,
        OSError,
        ParseError,
        UnknownFileTypeError,
        IndexError,
        StopIteration,
    ) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(destination)
